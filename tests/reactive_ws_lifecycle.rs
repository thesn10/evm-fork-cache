//! Subscription lifecycle of the pubsub `AlloySubscriber` against a scripted WebSocket node.
#![cfg(feature = "reactive-ws")]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use alloy_primitives::{Address, B256, U256};
use evm_fork_cache::alloy_network::Ethereum;
use evm_fork_cache::alloy_provider::{Provider, ProviderBuilder, WsConnect};
use evm_fork_cache::alloy_rpc_types_eth::Filter;
use evm_fork_cache::reactive::*;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, mpsc};
use tokio_tungstenite::tungstenite::Message;

type Subscriber<P> = AlloySubscriber<P, Ethereum>;

/// How long one `next_batch` poll runs before it counts as cancelled.
const POLL: Duration = Duration::from_millis(250);

#[derive(Default)]
struct NodeState {
    sequence: u64,
    /// Subscriptions the node still holds, by server id, with their parameters.
    live: BTreeMap<String, Value>,
    calls: Vec<(String, Value)>,
    head: u64,
    /// Logs `eth_getLogs` can return, filtered by block range only.
    history: Vec<Value>,
    fail_logs: bool,
    logs_delay: Duration,
    subscribe_delay: Duration,
    refuse: bool,
}

#[derive(Clone)]
enum Command {
    Push(String, Value),
    Kill,
}

#[derive(Clone)]
struct Node {
    state: Arc<Mutex<NodeState>>,
    commands: broadcast::Sender<Command>,
    url: String,
}

impl Node {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let state = Arc::new(Mutex::new(NodeState {
            head: 1000,
            ..NodeState::default()
        }));
        let (commands, _) = broadcast::channel(4096);
        let node = Node {
            state: state.clone(),
            commands: commands.clone(),
            url,
        };
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                if state.lock().unwrap().refuse {
                    continue;
                }
                tokio::spawn(serve(socket, state.clone(), commands.subscribe()));
            }
        });
        node
    }

    fn state(&self) -> MutexGuard<'_, NodeState> {
        self.state.lock().unwrap()
    }

    fn live(&self) -> usize {
        self.state().live.len()
    }

    fn calls(&self, method: &str) -> usize {
        self.state().calls.iter().filter(|c| c.0 == method).count()
    }

    /// `fromBlock` of every `eth_getLogs` received so far.
    fn window_starts(&self) -> Vec<u64> {
        self.state()
            .calls
            .iter()
            .filter(|c| c.0 == "eth_getLogs")
            .map(|c| quantity(&c.1[0]["fromBlock"]))
            .collect()
    }

    /// Newest live subscription whose filter names the pool `address`.
    fn subscription_for(&self, address: u8) -> String {
        let needle = format!("{:?}", Address::repeat_byte(address));
        self.state()
            .live
            .iter()
            .filter(|(_, params)| params.to_string().contains(&needle))
            .max_by_key(|(id, _)| quantity(&json!(id)))
            .map(|(id, _)| id.clone())
            .expect("a live subscription for the address")
    }

    fn push(&self, subscription: &str, pool: u8, block: u64) {
        let _ = self
            .commands
            .send(Command::Push(subscription.into(), wire_log(pool, block)));
    }

    fn kill(&self) {
        let _ = self.commands.send(Command::Kill);
    }
}

async fn serve(
    socket: tokio::net::TcpStream,
    state: Arc<Mutex<NodeState>>,
    mut commands: broadcast::Receiver<Command>,
) {
    let Ok(websocket) = tokio_tungstenite::accept_async(socket).await else {
        return;
    };
    let (mut sink, mut source) = websocket.split();
    let (replies, mut outbox) = mpsc::unbounded_channel::<Value>();
    loop {
        tokio::select! {
            message = source.next() => {
                let Some(Ok(message)) = message else { break };
                let Message::Text(text) = message else { continue };
                let request: Value = serde_json::from_str(&text).unwrap();
                let (mut reply, delay) = answer(&mut state.lock().unwrap(), &request);
                reply["jsonrpc"] = json!("2.0");
                reply["id"] = request["id"].clone();
                let replies = replies.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(delay).await;
                    let _ = replies.send(reply);
                });
            }
            Some(reply) = outbox.recv() => {
                if sink.send(Message::Text(reply.to_string().into())).await.is_err() {
                    break;
                }
            }
            Ok(command) = commands.recv() => match command {
                Command::Push(subscription, log) => {
                    let note = json!({
                        "jsonrpc": "2.0",
                        "method": "eth_subscription",
                        "params": {"subscription": subscription, "result": log},
                    });
                    let _ = sink.send(Message::Text(note.to_string().into())).await;
                }
                Command::Kill => {
                    state.lock().unwrap().live.clear();
                    break;
                }
            },
        }
    }
}

fn answer(state: &mut NodeState, request: &Value) -> (Value, Duration) {
    let method = request["method"].as_str().unwrap().to_string();
    let params = request["params"].clone();
    state.calls.push((method.clone(), params.clone()));
    let mut delay = Duration::ZERO;
    let reply = match method.as_str() {
        "eth_chainId" => json!({"result": "0x1"}),
        "eth_blockNumber" => json!({"result": format!("{:#x}", state.head)}),
        "eth_subscribe" => {
            state.sequence += 1;
            let id = format!("{:#x}", state.sequence);
            state.live.insert(id.clone(), params);
            delay = state.subscribe_delay;
            json!({"result": id})
        }
        "eth_unsubscribe" => {
            json!({"result": state.live.remove(params[0].as_str().unwrap()).is_some()})
        }
        "eth_getLogs" if state.fail_logs => {
            delay = state.logs_delay;
            json!({"error": {"code": -32602, "message": "query exceeds max topics"}})
        }
        "eth_getLogs" => {
            delay = state.logs_delay;
            let from = quantity(&params[0]["fromBlock"]);
            let to = quantity(&params[0]["toBlock"]);
            let logs: Vec<_> = state
                .history
                .iter()
                .filter(|log| (from..=to).contains(&quantity(&log["blockNumber"])))
                .collect();
            json!({"result": logs})
        }
        _ => json!({"result": null}),
    };
    (reply, delay)
}

fn quantity(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
}

/// A log of pool `pool`; each pool has its own address and topic.
fn wire_log(pool: u8, block: u64) -> Value {
    json!({
        "address": Address::repeat_byte(pool),
        "topics": [B256::repeat_byte(pool)],
        "data": "0x",
        "blockHash": B256::from(U256::from(block)),
        "blockNumber": format!("{block:#x}"),
        "transactionHash": B256::from(U256::from(block * 1000 + u64::from(pool))),
        "transactionIndex": "0x0",
        "logIndex": "0x0",
        "removed": false,
    })
}

/// Interest in pool `address` under the event `topic`; equal topics merge into one filter.
fn interest(address: u8, topic: u8) -> [ReactiveInterest<Ethereum>; 1] {
    [ReactiveInterest::Logs(LogInterest {
        provider_filter: Filter::new()
            .address(Address::repeat_byte(address))
            .event_signature(B256::repeat_byte(topic)),
        local_matcher: None,
        route_key: None,
    })]
}

fn owner(name: &str) -> HandlerId {
    HandlerId::new(name.to_owned())
}

async fn provider(node: &Node) -> impl Provider<Ethereum> + Clone + use<> {
    let ws = WsConnect::new(node.url.clone())
        .with_retry_interval(Duration::from_millis(50))
        .with_max_retries(100);
    ProviderBuilder::new()
        .disable_recommended_fillers()
        .connect_ws(ws)
        .await
        .unwrap()
}

fn subscriber<P: Provider<Ethereum>>(provider: P, config: SubscriberConfig) -> Subscriber<P> {
    AlloySubscriber::new(provider, SubscriberMode::PubSub, config)
}

/// One bounded poll: `None` if nothing arrived in time, else the delivered blocks or the error.
async fn poll<P>(subscriber: &mut Subscriber<P>) -> Option<Result<Vec<u64>, SubscriberError>>
where
    P: Provider<Ethereum> + Send + Sync,
{
    let result = tokio::time::timeout(POLL, subscriber.next_batch())
        .await
        .ok()?;
    Some(result.map(|batch| {
        batch.map_or_else(Vec::new, |batch| {
            batch
                .records()
                .iter()
                .filter_map(|record| record.context.block.as_ref().map(|block| block.number))
                .collect()
        })
    }))
}

/// Let the pubsub service forward what it was told.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn filter_changes_and_drop_leave_no_subscription_behind() {
    let node = Node::start().await;
    let provider = provider(&node).await;
    let mut subscriber = subscriber(provider.clone(), SubscriberConfig::default());

    for address in 1..=6 {
        let name = owner(&format!("o{address}"));
        subscriber
            .add_interest_owner(name, &interest(address, 1))
            .unwrap();
        poll(&mut subscriber).await;
        settle().await;
        assert_eq!(node.live(), 1, "after change {address}");
    }

    drop(subscriber);
    settle().await;
    assert_eq!(node.live(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_connects_leave_one_subscription() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    node.state().subscribe_delay = Duration::from_millis(900);
    subscriber
        .add_interest_owner(owner("o1"), &interest(1, 1))
        .unwrap();

    for _ in 0..3 {
        assert!(poll(&mut subscriber).await.is_none());
    }
    node.state().subscribe_delay = Duration::ZERO;
    tokio::time::sleep(Duration::from_millis(300)).await;
    poll(&mut subscriber).await;

    assert_eq!(node.live(), 1);
    assert_eq!(node.calls("eth_subscribe"), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn abandoned_connect_for_an_outdated_filter_is_released() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    node.state().subscribe_delay = Duration::from_millis(400);
    subscriber
        .add_interest_owner(owner("o1"), &interest(1, 1))
        .unwrap();
    assert!(poll(&mut subscriber).await.is_none());

    node.state().subscribe_delay = Duration::ZERO;
    subscriber
        .add_interest_owner(owner("o2"), &interest(2, 1))
        .unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    poll(&mut subscriber).await;
    settle().await;

    assert_eq!(node.live(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn drop_returns_at_once_without_a_socket_or_service() {
    for retries in [100, 1] {
        let node = Node::start().await;
        let ws = WsConnect::new(node.url.clone())
            .with_retry_interval(Duration::from_millis(10))
            .with_max_retries(retries);
        let provider = ProviderBuilder::new()
            .disable_recommended_fillers()
            .connect_ws(ws)
            .await
            .unwrap();
        let mut subscriber = subscriber(provider, SubscriberConfig::default());
        subscriber
            .add_interest_owner(owner("o1"), &interest(1, 1))
            .unwrap();
        poll(&mut subscriber).await;

        node.state().refuse = true;
        node.kill();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let started = Instant::now();
        drop(subscriber);

        assert!(started.elapsed() < Duration::from_millis(100));
    }
}

/// One pool subscribed, its first log delivered through block `block`.
async fn delivered_at<P>(node: &Node, subscriber: &mut Subscriber<P>, block: u64)
where
    P: Provider<Ethereum> + Send + Sync,
{
    subscriber
        .add_interest_owner(owner("o1"), &interest(1, 1))
        .unwrap();
    assert!(poll(subscriber).await.is_none());
    node.push(&node.subscription_for(1), 1, block);
    assert_eq!(poll(subscriber).await.unwrap().unwrap(), [block]);
}

#[tokio::test(flavor = "multi_thread")]
async fn failing_backfills_keep_at_most_one_staged_subscription() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    delivered_at(&node, &mut subscriber, 990).await;
    node.state().fail_logs = true;

    for address in 2..=5 {
        let name = owner(&format!("o{address}"));
        subscriber
            .add_interest_owner(name, &interest(address, 1))
            .unwrap();
        assert!(poll(&mut subscriber).await.unwrap().is_err());
        settle().await;
        assert_eq!(node.live(), 2, "old stream plus one replacement");
    }

    node.state().fail_logs = false;
    assert!(poll(&mut subscriber).await.is_none());
    settle().await;
    assert_eq!(node.live(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn aborted_owner_keeps_the_old_stream_delivering() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    delivered_at(&node, &mut subscriber, 990).await;
    let old = node.subscription_for(1);
    node.state().fail_logs = true;
    subscriber
        .add_interest_owner(owner("o2"), &interest(2, 1))
        .unwrap();
    assert!(poll(&mut subscriber).await.unwrap().is_err());

    subscriber.remove_interest_owner(&owner("o2"));
    node.push(&old, 1, 991);

    assert_eq!(poll(&mut subscriber).await.unwrap().unwrap(), [991]);
    settle().await;
    assert_eq!(node.live(), 1);
    assert!(node.state().live.contains_key(&old));
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_grown_filter_catches_up_and_from_the_one_it_replaces() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    subscriber
        .add_interest_owner(owner("busy"), &interest(1, 1))
        .unwrap();
    subscriber
        .add_interest_owner(owner("quiet"), &interest(2, 2))
        .unwrap();
    assert!(poll(&mut subscriber).await.is_none());
    node.push(&node.subscription_for(2), 2, 10);
    assert_eq!(poll(&mut subscriber).await.unwrap().unwrap(), [10]);
    node.push(&node.subscription_for(1), 1, 999);
    assert_eq!(poll(&mut subscriber).await.unwrap().unwrap(), [999]);

    subscriber
        .add_interest_owner(owner("fresh"), &interest(3, 3))
        .unwrap();
    assert!(poll(&mut subscriber).await.is_none());
    assert_eq!(node.window_starts(), [] as [u64; 0]);

    subscriber
        .add_interest_owner(owner("busy2"), &interest(4, 1))
        .unwrap();
    poll(&mut subscriber).await;
    assert_eq!(node.window_starts()[0], 999);
    assert!(node.window_starts().iter().all(|from| *from == 999));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_window_still_moves_the_anchor() {
    let node = Node::start().await;
    let mut subscriber = subscriber(provider(&node).await, SubscriberConfig::default());
    delivered_at(&node, &mut subscriber, 990).await;

    subscriber
        .add_interest_owner(owner("o2"), &interest(2, 1))
        .unwrap();
    assert!(poll(&mut subscriber).await.is_none());
    let first = node.window_starts().len();
    node.state().head = 1010;
    subscriber
        .add_interest_owner(owner("o3"), &interest(3, 1))
        .unwrap();
    assert!(poll(&mut subscriber).await.is_none());

    assert_eq!(node.window_starts()[0], 990);
    assert_eq!(node.window_starts()[first], 1000);
}

/// Overflow a two-slot channel with blocks 991..=1010, all of them also on the node.
async fn overflow<P>(node: &Node, subscriber: &mut Subscriber<P>)
where
    P: Provider<Ethereum> + Send + Sync,
{
    delivered_at(node, subscriber, 990).await;
    let subscription = node.subscription_for(1);
    node.state().head = 1010;
    node.state().history = (991..=1010).map(|block| wire_log(1, block)).collect();
    for block in 991..=1010 {
        node.push(&subscription, 1, block);
    }
    settle().await;
}

/// Every block delivered until the subscriber goes quiet.
async fn drain<P>(subscriber: &mut Subscriber<P>) -> Vec<u64>
where
    P: Provider<Ethereum> + Send + Sync,
{
    let mut blocks = Vec::new();
    while let Some(batch) = poll(subscriber).await {
        blocks.extend(batch.unwrap());
    }
    blocks.sort_unstable();
    blocks
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_gap_recovery_is_made_up() {
    for fails in [false, true] {
        let node = Node::start().await;
        let config = SubscriberConfig {
            log_channel_size: Some(2),
            ..SubscriberConfig::default()
        };
        let mut subscriber = subscriber(provider(&node).await, config);
        overflow(&node, &mut subscriber).await;

        node.state().fail_logs = fails;
        if !fails {
            node.state().logs_delay = Duration::from_millis(600);
        }
        let interrupted = poll(&mut subscriber).await;
        assert_eq!(interrupted.is_some_and(|result| result.is_err()), fails);
        node.state().fail_logs = false;
        node.state().logs_delay = Duration::ZERO;

        assert_eq!(
            drain(&mut subscriber).await,
            (991..=1010).collect::<Vec<_>>()
        );
        assert_eq!(subscriber.stream_gap_stats().log_gaps_healed(), 1);
    }
}
