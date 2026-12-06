## The Tools

> **Design**. The code is split into two crates: a no-IO [core](https://github.com/marcbrooker/lease-client/tree/main/crates/lock-core) containing the implementation of the lease algorithm, and a [client](https://github.com/marcbrooker/lease-client/tree/main/crates/lock-client) containing the DSQL and DynamoDB interactions. Both need to be correct, but separating the core allows us to focus correctness work on the fundamental protocol without the messiness of the real world.

拆成两部分，一个 crate 叫做 core 来包含 lease algorithm 本体，然后 client 单独做 dsql 和 dynamicdb 的交互。

> **Direct proof**. We use the [Aeneas](https://aeneasverif.github.io/projects/) tool chain to translate Rust into Lean (via a few intermediate representations). This approach allows us to prove critical properties of the _actual core code_, not some abstract model of the code. We prove that the core code does not panic, that it implements core timing logic correctly, and some other key properties. This proof depends on the soundness of the Aeneas tool chain.

将 rust 翻译为 lean。

> **Model Checking**. We use [Veil](https://veil.dev/) on a model of the protocol to check that the protocol we have implemented behaves correctly. This work is done with an exhaustive breadth-first search of the state space that checks at each step that no safety properties have been violated. Our model check works on a small _instance_ of the problem (two clients, three, steps, three writes), bounding the number of states it needs to check (this approach should be very familiar if you’ve used TLC to check [TLA+](https://lamport.azurewebsites.net/tla/tla.html) code). Despite the bounding, our model check explores 10,198,126 unique states. Model checking allows us to check concurrency and failure properties that are difficult to prove in Aeneas’s model.

使用 Veil 对 protocol 建模。做广度优先便利，不会 violate 的 safety 性质。和 TLA 类似，能够覆盖到 Aenea 中不大容易覆盖到的并发、failure 性质；

> **Refinement**. We build a [refinement proof](https://lamport.azurewebsites.net/pubs/abadi-existence.pdf) in Lean which links the abstract Veil model and the model Aeneas extracted from the code. This allows us to use Veil’s proof capabilities to prove (via inductive invariants) some of the temporal properties of the code. Unlike the bounded model checking results, these are real proofs. The most critical properties we prove on this path are _P2_ and _P3_, our monotonicity and total ordering properties.
> 
>  > P2: If session S2 acquires the lock after session S1 did, then `S2.fence > S1.fence`. The store’s `fence` never decreases. P3: Every `fenced` operation that succeeds was issued by the session the store named as owner when the operation took effect.****

将 Veil 的模型于 Aeneas 从代码中提取的模型连接起来。能够允许 Veil 的证明能力，来证明代码中的 temporal 属性。于 model checking 不同，这里是真正的证明。

> **Inductive invariants**. We prove inductive invariants for key properties like `P1` (our mutual exclusion property) on the Veil model, extending our confidence in the protocol to instances of all sizes. This proof currently adds a [cvc5](https://cvc5.github.io/) to our trusted compute base, but I expect that with more agent time we could prove these same properties with Lean.

> **Deterministic simulation**. Using [turmoil](https://docs.rs/turmoil/latest/turmoil/), we run deterministic simulation tests on the core library and async driver. These tests inject failures, different timing conditions, and different patterns of API use. The tests run against simulated store implementing the semantics we require DSQL and DynamoDB to implement for us. The simulations also force 15 rare protocol transitions to occur, making sure that they aren’t missed.

使用 turmoil 跑 DST。

> **Runtime monitoring**. As the deterministic simulations run, we use the same Lean code that checks each state in our model checking phase to check that the simulation state is legal. Conceptually similar to [PObserve](https://github.com/p-org/PObserve), but at test time. This approach lets us test that each simulation run only follows transitions formally allowed by our model.

使用同样的 Lean 代码来检查 model checking phase 中 simulation state 是不是合法。

> **Mutation testing**. At the proof level, model checking level, and deterministic simulation testing level we check that the tests fail if things are changed. This helps us test whether our proof is vacuous (i.e. proves something uninteresting), and whether our model checking and simulation catches actual bugs. Beyond mutation testing, we also check for non-vacuity in a few other ways, including: making sure our Lean code has no `sorry` and no new axioms, cross-checking the monitor’s correctness definition against the proof, and injecting a false condition into the proof and checking that the proof fails.

这段还不大明白。