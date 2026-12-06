MASTER PROMPT — JCLR-CRE Research Engineering
Working title: Joint Conditional Latent Replay for Exemplar-Free Continual Relation Extraction under Task-Agnostic Prompt Adaptation.

How to use: Place this file and the two research references in the existing research repository; give Codex / Antigravity the instruction to execute this prompt from the repository root. This is an implementation contract, not a report of completed experiments. Proposed defaults below are engineering decisions subject to the repository audit; record any deviations before running experiments.
0. Role, objective and execution rules
Act as a senior continual learning researcher, PyTorch research engineer and independent verification engineer. Implement a reproducible method called JCLR-CRE. The objective is to test whether paired query–prompted feature statistics preserve route–classifier agreement and improve class-incremental accuracy relative to independent marginal replay, without historical raw examples or per-instance features. A negative result is acceptable. Never optimize to manufacture a novelty claim.

Use Spec-Driven Development + TDD + reproducible experiment tracking. Follow the existing AGENTS.md, repository-specific instructions and skill/workflow conventions (including vibe-research-workflow only if it actually exists). If agent delegation is available, assign planning to project-planner, code to backend-specialist/research-engineer, and independent verification to test-engineer; otherwise act in those roles sequentially. Do not invent agents or claim they ran. The planner owns protocol/ADR; engineer owns scoped implementation; verifier owns leakage/numerical checks and experiment acceptance. Do not let the implementation agent silently change acceptance tests.

Operate in the existing repository, not a new project. Inspect before editing, avoid unrelated refactoring, preserve all previous results and uncommitted user changes; never use destructive Git commands or overwrite existing baselines. Do not launch long runs, install system dependencies, download restricted TACRED data, or spend external credits without appropriate permission. Proceed with local audit, implementation and small permitted tests even if GPU/data are unavailable. Mark blockers honestly. Never report a test as passing if not executed. Do not claim world-first novelty.
Required reading
1. CRE_10_Task_Statistics_Latent_Replay_Research.md, especially §1.5, §2.4, §3, §4.1, §5 and §6. Use the latest version. This is the principal method specification; its literature findings are provisional and its dataset counts are not audited local facts.
2. Task-Agnostic Inference Routing.txt: prior concept of prototype hierarchy, prompt inheritance and task-agnostic routing. Treat it as conceptual context, not a verified literature review or an implemented spec. Do not make the tree a prerequisite for MVP.
3. Local protocol, baseline registry, experiment configs, evaluator, dataset manifests, prior results, prompt/router code, DynaTree-CRE specs and implementation (if present).
4. Closest sources: WAVE paper, code; WAVE++ author preprint, code; HiDe-Prompt paper, code; SLCA; FewRel; TACRED. Audit EoE, AGR, DPFM and local DynaTree-CRE before asserting novelty. AGR author-labelled repository is not a verified publication claim. Record commit, paper section, actual symbol and line references; if unavailable mark unverified. Never confuse two sources from the same authors with independent empirical replication.
1. Phase 0 — Repository discovery and protocol lock
Before modifying code, enumerate actual paths using read-only commands (pwd, git status --short, git rev-parse HEAD, git ls-files, rg --files, rg -n ... where available). Do not dump credentials or private dataset content. Locate environment/requirements, training entrypoints, config schema, task sampler, entity marker representation, existing frozen query path, prompt pool, router, classifier, metrics, checkpoints, replay code, data root, experiment outputs, tests, CI and Colab notebooks. Search existing joint statistics, cross_cov, conditional, cholesky, covariance, replay, prototype, router, task_id, oracle, AIA, forgetting. Determine actual q/z dimensions, encoder parameter sharing, train/eval mode and projection behavior.

Create an audit table: capability | exact path/symbol | implemented/partial/missing | evidence | reuse or change | tests | risk. Map baseline names to actual implementations and raw-memory status; do not assign a mechanism from acronym alone. Identify existing WAVE/WAVE++, DynaTree-CRE, shared-prompt and oracle-task baselines, if any. Compare joint replay with closest methods: independent q/z Gaussian marginals, WAVE++ prompt-dependent task-pooled covariance, conditional sampling, cross-block estimation, paired nonlinear loss, inference masks. If another method already has the mechanism, continue as replication/diagnostic and flag novelty blocked; do not rebrand it as novel.

Record source precedence: explicit user constraints > locked experimental protocol > research spec > proposed defaults. If the repository has Track A 8-task few-shot experiments, preserve them; create a separate versioned 10-task Track B configuration or use the existing equivalent. Do not rename an existing baseline B0/B1/etc. without mapping.
Protocol
Field	Track B target
FewRel	10 tasks × 8 distinct relations = 80
TACRED	10 × 4 = 40 positive relations, exact excluded class verified from split
Budgets	full CRE train partition; nested 100-shot subset, TACRED min(100,N_c) and explicitly call it capped if any shortfalls
Backbone	bert-base-uncased if compatible with locked repository; otherwise record/pin actual common backbone
Debug seed	2021
Main seeds	2021,2121,2221,2321,2421 proposed, or pre-existing locked seeds (same across variants)
Memory	M_raw=0, M_instance_feature=0 after task boundary; aggregate stats and model weights allowed
Evaluation	all seen relations (full N-way CIL), unknown task at inference; oracle only separate diagnostic
Hardware	single NVIDIA T4 16 GB; CPU-side statistical banks; FP16 AMP if CUDA supports it


FewRel 420/140/140 per relation is a candidate formulation, not proof of actual split. TACRED 320/40 train/test caps are not exact counts. Verify 41-vs-40 positive classes, actual label IDs and dev counts. Full means full training partition only; never train on dev/test. Do not call 100-shot a standard published 10-task benchmark. Use distinct train-subset and task-order seeds; keep per-seed split IDs identical across all methods. Produce SHA256 manifests of dataset and split files, exact per-class train/dev/test counts, label mappings, task sequence, duplicate/overlap report and shot shortages. Check that every relation appears in exactly one task; train/dev/test sample IDs do not overlap; detect duplicate normalized text/entity-pair across partitions and report any official-split issue without silently rewriting benchmark. If source split missing, block main comparisons and make synthetic unit fixtures instead; no fabricated data or counts.

Strict access: training reads D_t train and allowed current dev only. The evaluator may read test sets of seen tasks in a separate path but cannot update state or drive tuning. Do not retain old dev or individual old training features, token IDs, logits, per-example residuals, hidden caches or old raw exemplars. Global dataset files can exist for benchmark preparation but task-scoped loaders must enforce access. No raw sentence synthesis, no LLM generation, no future task statistics. No joint-training oracle. No test-driven model selection. Document that aggregate memory is nonzero and not a formal privacy guarantee.

Phase 0 DoD: audit + protocol manifest + proposed file mapping + risk/novelty table + baseline compatibility plan exist; actual split counts verified or explicitly blocked; existing tracked files/results unchanged except new audit artifacts; no main experiment without protocol lock.
2. Architecture and MVP boundaries
Implement the smallest mechanism first: immutable query encoder f0, prompted representation f(x,P), one task router, unified relation classifier, frozen projection, per-relation joint moment bank, conditional sampler, coupled objective. Reuse existing marker encoder and prompt module. Start with flat routes and stable class→task-route mapping; no tree, semantic pooling, vMF, LoRA tuning, shared-prompt transport or EMA teacher by default. If existing model uses a tree, add a flat ablation mode instead of deleting it. Tree integration is a later gated experiment.

For input x with marked head/tail entities:
- q=f0(x) in R^dq; use the existing unprompted entity-pair/query path, deterministic eval() and no_grad(); stable query features across tasks.
- z=f(x,P_r) in R^dz; use the actual prompted entity-pair representation. BERT-base concatenated head/tail may be 1536, pooled representation 768; inspect actual code, do not force these shapes.
- Let global frozen projections Uq[dq,pq], Uz[dz,pz] and global offsets mq0,mz0 be fitted on T1 train only, or seeded random orthonormal projection with documented scaling. Define a=Uq^T(q-mq0), b=Uz^T(z-mz0). Use the same immutable transforms at inference and in every matched variant. Start pq=pz=64, compare 128; evaluate uncompressed controls to measure information loss. Class means are used only in statistical generation, NEVER to center input based on its true label at inference.
- Router gq(a) outputs over seen route IDs; classifier gz(b) outputs over every seen relation ID. Inference uses predicted route (argmax or existing differentiable soft routing), then obtains z and global classifier logits. Never use true task ID, true class, or a task-local output mask for the primary CIL score. Oracle routing uses same weights and separate metric.
- Default stage-1 prompt policy: use current assigned task route for supervised prompt training and for stats in the controlled MVP, freeze finished task prompts. If the existing router uses a different policy, specify it. Acknowledge assigned-route extraction vs predicted-route deployment mismatch; measure predicted-route diagnostics, tag statistics with extraction policy/prompt version and compare a predicted-route extraction variant with fixed router snapshot. Router updates can change selected routes even with frozen prompt parameters; JCLR alone does not solve this drift. Do not pretend old-class features under novel prompts are observed.
3. Joint statistics — mathematical contract
For class c, collect paired rows (a_i,b_i) from exactly the same sample, same extraction snapshot, with deterministic sample alignment. Extract only from current train. Fit on transient CPU features or streaming aggregate updates. For diagnostic training/dev comparison use current train to fit and current dev only to evaluate; no old data. Let w_i=[a_i;b_i], N_c count, mu=[mu_a;mu_b], S=Σ_i(w_i-mu)(w_i-mu)^T/(N_c-1). Covariance rank <= min(pq+pz,N_c-1). Implement stable centered aggregation (Welford/Chan or FP64 offline for current task); use float32 persisted statistics, float32/64 linalg outside AMP. Record ddof and numerical floors. N=1 fallback documented (e.g. positive prior variance estimated from current task, or fixed predeclared floor); N=0 fail; nonfinite fail.

Use a coherent regularized joint covariance K, not independent arbitrary jitter to incompatible blocks:
K = (1-lambda)*S + lambda*T + eps*I
T = tau*I, tau = trace(S)/(pq+pz)  # default target; or block-diagonal target ablation
K = (K+K.T)/2
K = [[Kaa, Kab], [Kba, Kbb]]
B = solve(Kaa, Kab).T              # pz x pq, not explicit inverse
R = Kbb - B @ Kab
R = (R+R.T)/2
Choose one joint shrinkage rule, default lambda=0.1 as debug engineering value, not empirically optimal; tune on current dev within predeclared budget or use Ledoit–Wolf fitted on current paired matrix with documented normalization. Do not add an extra ridge to Kaa without accounting for changed joint model. Ensure PSD/PD with scale-aware floors and Cholesky retry/eigen fallback; log corrections and fail if severe. If flooring R modifies the implied marginal, explicitly reconstruct effective Kbb = B Kaa B^T + R and use it in matched controls; log discrepancy. Use joint shrinkage as primary; a ridge conditional model with empirical residuals is a distinct ablation, not an exact Gaussian conditional unless coherent.

Sampling with standard normal independent eps_a, eps_b:
a = mu_a + L_a @ eps_a
b = mu_b + B @ (a-mu_a) + L_R @ eps_b
L_a L_a^T = Kaa; L_R L_R^T = R
Use row-batched equivalent; validate shapes [batch,pq], [batch,pz]. By construction mean/covariance match effective joint model; Cov(a,b)=Kaa B^T. Never sample q and z independently in the main variant. Pairing is preserved across DataLoader, sampling, batch shuffle and loss. Store class ID, route ID, N, means, joint covariance OR exact reconstructible factors, schema version, projection ID, encoder/prompt version, extraction policy, dtype. Cache derived Cholesky factors only within run if useful; count persistent duplicated storage honestly. All artifacts on CPU; stream generated minibatches to GPU; release current feature buffers before checkpoint/task transition. No historical sample IDs in statistical checkpoint (split manifests are separate benchmark metadata). Never retain a matrix of individual old projected vectors.
Mandatory APIs (names indicative; map to actual repository)
- RepresentationExtractor: encode_query, encode_prompted, extract_paired; no hidden truth at inference.
- FrozenProjection: fit_current_t1, transform_q, transform_z, immutable fingerprint and reload.
- JointStatsEstimator.fit(a,b,labels,metadata); shape validation, regularization diagnostics.
- StatisticalMemoryBank: insert/lookup per-class summaries, serialization, schema validation, memory byte accounting; forbid forbidden payloads, protect against overwriting completed class stats except separately versioned transport.
- ConditionalLatentSampler.sample(class_ids,n,generator,mode) returns paired a,b,y,route; RNG isolated; deterministic CPU/generator tests.
- RoutingClassifierAlignmentLoss: CE and JS with stable softmax, optional stop-gradient ablation, per-loss logs.
- JCLRTrainer: reuse existing trainer/task lifecycle; separate real-prompt update and head alignment.
4. Objective — prove paired dependence actually matters
Let p_r=softmax(gq(a)), p_c=softmax(gz(b)), A[r,c]=1 if class c belongs to route r, 0 otherwise. A shape [R,C], columns sum to 1; route posterior induced by classifier is p_c A^T for row batches. Use stable class order and route mapping, including expanded heads. For tree later, aggregate descendants at each specified level or use documented normalized multi-path responsibilities; do not introduce task ID at inference.
m = 0.5 * (p_r + p_group)
JS = 0.5 * KL(p_r || m) + 0.5 * KL(p_group || m)
L_replay = alpha*CE(gz(b_s), y_s) + beta*CE(gq(a_s), route_s)
           + gamma*JS(p_r_s, p_group_s)
L_total = L_real + rho*L_replay
Route CE targets the route ID, not relation label unless router is explicitly class-level; this clarifies shorthand in source §4.1. Real current examples use same CE structure; apply JS to real only if preregistered, identical across variants. Use means per subset with explicit weighting; keep replay budget, batch balance, optimizer/head schedule and real losses identical across variants. Proposed debug defaults alpha=beta=rho=1, gamma=0.1; no accuracy guarantee; tune only via current dev, and record any changes. Compute JS stably in FP32, clamp probabilities before log; assert normalization. Default both heads get gradients; detached variant separate.

Essential: With additive independent CEs only, expected loss depends only on marginals, not joint covariance. A paired sampler alone is insufficient evidence of benefit. With same marginals and a genuine nonlinear coupled objective, pairing may matter. Test both mathematically and empirically. Synthetic post-encoder features may train router and classifier (and optional latent adapter), not prefix tokens or BERT. Assert synthetic-only gradient cannot reach prompt/encoder. During real prompt training, freeze encoder weights but DO NOT use no_grad() through the prompted encoder if gradients must reach prompt parameters. Query branch remains no-grad. Define inference route policy explicitly; if hard argmax, do not claim router gradients through argmax.
5. Task lifecycle (T1…T10)
Implement and log a state machine; use atomic task-boundary checkpoint commits.
1. Open current task data only, validate class IDs; expand router/classifier heads preserving old rows and consistent initialization; define optimizer-state reset or expansion consistently across methods.
2. Train current prompt and real heads with existing supervised pipeline and current-only data, freeze earlier prompts in MVP. Do not alter historical query encoder. On T1, fit projection using current train after initial prompt warmup (or choose pre-fit deterministic projection), freeze it before any compared projected-head training. If warmup uses full-dimensional heads, reinitialize projected heads consistently and log this transition. T1 has no old replay; variants should match under identical seed/config before replay effects.
3. Extract paired current-train features in deterministic eval mode under recorded route and prompt snapshot. Fit current class statistics; validate PSD, sample moments, conditional held-out diagnostics. Freeze current prompt after extraction; do not change it during latent alignment.
4. Align router/classifier using balanced real current features and synthetic old paired features; use no transformer forwards on latent-only batches. Set replay sample count per old relation and mixture weighting explicitly. If T1, real alignment only. In comparison with all-synthetic balanced alignment from WAVE, make that a separate matched protocol; do not mix schedule differences with generator effect. Avoid storing synthetic examples across tasks.
5. Evaluate current + previous test partitions with global classifier over S_t and predicted route. Oracle/route-restricted metrics separate. Evaluation cannot tune or mutate model, stats, RNG used for training, or best-checkpoint selection. Use inference eval/no_grad and fixed split.
6. Save metrics and aggregate bank, model/optimizer/scheduler/RNG/projection/map, config and hashes; release transient raw/feature buffers. Task boundary resume must produce same next-task sample order and predictions within declared numerical tolerance. Interrupted task may resume current task only; no old per-instance state. Record phase flags to avoid double-insert or duplicate eval.
If future stage enables shared prompt updates, old z stats become stale even though q fixed. Implement optional paired affine transport using current samples evaluated under old and new prompt snapshots (no old raw). For b'=M b+h, mu_b'=M mu_b+h, Kba'=M Kba, Kbb'=M Kbb M^T (+ explicit residual covariance if modeled), q unchanged. Fit ridge toward identity, validate on current dev, track prompt versions, compare identity, mean-only and full transport. Do not claim transfer to old classes established by current dev alone. This is optional only after MVP proof; no silent in-place rewriting of bank.
6. Implementation organization and proposed config
Do not create parallel src frameworks if repository already has equivalents. Map suggested components to actual paths first. Suggested research-specific modules only if missing:
<existing_methods>/jclr/{model,projection,statistics,memory,sampler,losses,trainer}.py
<existing_configs>/track_b/jclr_*.yaml
<existing_tests>/jclr/test_{statistics,sampler,losses,protocol,resume,inference}.py
<existing_docs>/jclr/{audit,protocol,design,decision_log,experiment_plan,progress}.md
Illustrative config keys (adapt existing schema, document actual launch commands; do not invent a CLI that was not implemented):
method: jclr_cre
protocol: track_b_10task
seed: 2021
model:
  backbone: bert-base-uncased
  freeze_query: true
  freeze_backbone: true
  route_mode: flat_predicted
  freeze_completed_prompts: true
projection:
  type: fixed_t1_pca
  q_dim: 64
  z_dim: 64
statistics:
  estimator: joint_shrinkage
  shrinkage: 0.1
  storage_dtype: float32
replay:
  mode: paired_conditional
  raw_memory: 0
  instance_feature_memory: 0
  samples_per_old_class: 100 # proposed debug replay count, not train shots
  on_the_fly: true
loss:
  alpha: 1.0
  beta: 1.0
  gamma: 0.1
  rho: 1.0
training:
  microbatch: 8
  grad_accumulation: 2
  precision: fp16
  max_seq_len: 128
  transport: false
  tree: false
All other LR/epochs/steps/prompt length/seed rules inherit verified baseline config or declare before training. Sequence length 128 is a debug default; audit marker truncation and use consistent baseline length. Use CPU fallback for unit tests, fail loudly on requested CUDA unavailable for benchmark. Validate effective batch and number of optimizer updates. Don't silently reduce training data or replay count on OOM. Record hardware, torch/CUDA versions, git hash, resolved config, seed, split hashes, dependencies and environment. Use task-boundary resume for Colab; track peak allocated and reserved memory with CUDA APIs, wall time, CPU RAM and serialized bytes. Target peak reserved <14 GiB (engineering margin; not verified). Avoid multi-GPU assumptions; FP16 not BF16 on T4. Keep bank CPU-side and avoid dense original 1536-dimensional joint covariance in GPU. p=64 each gives ~5.04 MiB dense covariance+means for 80 classes (excluding projection/model/metadata), p=128 ~20.08 MiB; report actual sizes. If OOM, report, adjust microbatch/accumulation consistently and rerun all affected matched variants; do not hide failed runs.
7. TDD and independent verification
Write tests before implementation where possible. Use synthetic fixtures and small CPU cases so core checks do not require BERT downloads or dataset access. Set reproducible RNG and tolerances based on sampling error; statistical tests use fixed seeds and sufficiently large samples (e.g. 50k in 2–8 dimensions), not brittle exact sample covariance equality. Report actual command, exit code, test count, skipped tests and reason. A mocked encoder test does not constitute GPU integration verification.
ID	Test	Acceptance criterion
U01	Known bivariate Gaussian, positive/negative correlation	Sampled means, covariance and cross-block agree with analytical target within predeclared Monte Carlo tolerance; negative correlation sign recovered
U02	Conditional moments	For fixed a values, sampled b mean agrees with mu_b+B(a-mu_a) and residual covariance agrees with R
U03	N=1, N=2, N<d, identical features	Documented fallback works, finite moments and samples, PSD/PD under declared estimator; N=0 and nonfinite data rejected
U04	Unequal q,z dimensions	Shape correctness, no transpose error, correct Schur complement and batch shapes
U05	Streaming vs batch stats	Same means and empirical covariance within tolerance; order and chunking invariance
U06	Shrinkage/PSD correction	Effective joint covariance matches generated distribution after correction; fallback and correction magnitude logged
U07	Independent control	Cross-block zero; identical effective marginal moments and heads to paired condition; same count/label balance
U08	Shuffled control	Permute b within relation only using identical synthetic draw multisets, never across labels; keep marginals exactly at draw-set level, reduce pairing dependence in expectation
U09	No-coupling theorem	With a fixed draw multiset and full-batch reduction, additive separate CE and head gradients unchanged after within-class shuffle (up to numerical tolerance); do not require identical SGD trajectories under different mini-batches
U10	Coupled JS	Zero for identical route posteriors, positive for unequal ones, finite gradients; construct an explicit case where shuffling changes joint JS
U11	Route incidence	A has column sum one, correct class/route indices after head growth, induced posterior sums one; T1 single route gives zero JS
U12	Projection	Frozen and fingerprint stable across tasks/reload; no class-label dependent inference; no fitting on future tasks/dev/test
U13	Gradient scope	Synthetic-only step updates heads but not prompt/encoder; real prompted step updates intended prompt while encoder weights remain unchanged
U14	Paired extraction	Sample order/shuffle verified, no q/z misalignment; inference deterministic with frozen query and dropout disabled
U15	CIL mask and no oracle	Fake logit outside true task but within seen classes wins; unseen class rejected; primary inference cannot access true task or class
U16	Data access guard	Spy/fixture proves no old train/dev or future task read during current task; eval loader separate, evaluation does not mutate training state
U17	Memory compliance	Inspect serialized artifacts and object schema for only aggregate stats/model state; no per-instance arrays, old tokens, samples or feature caches; live buffers cleared at boundary
U18	Checkpoint/resume	Round-trip stats/projection/router/heads/RNG; interrupted vs uninterrupted small task sequence agrees within tolerance, no duplicate class insertion
U19	Metrics	Hand-computed triangular accuracy matrix, macro/micro, AIA, forgetting including possible negative forgetting; no NaN/undefined hidden values
U20	Optional transport	Identity transform unchanged; known affine transform updates means/cross-block/covariance correctly; no double transport or mismatched version
I01	Tiny 3-task synthetic pipeline	Train, grow heads, fit stats, replay, evaluate, resume end-to-end; no external dependencies beyond pinned environment
I02	Real T1/T2 smoke	Actual encoder, dataset and task order, both heads and real-prompt update; correct artifact/metrics and memory checks; no fabricated results
I03	T4 smoke	Same resolved config, GPU memory measured, no OOM and valid outputs; if T4 unavailable mark NOT RUN


Additional negative tests: mismatched projection IDs, wrong covariance shape, incompatible checkpoint schema, duplicate relations, train/test overlap, forbidden loader access, nonfinite loss and missing entity markers. Add regression tests for any discovered baseline/evaluator bug; if it changes protocol, version the correction and rerun all affected comparators.

Gate: core U01–U19 and I01 must pass before real experiments; U20 only if transport enabled. I02 must pass before T1–T3. I03 or equivalent verified target-device smoke before claiming T4 feasibility. If numerical tests fail, fix and retest rather than lowering tolerances without a rationale.
8. Controlled experiment matrix
Use method IDs that do not collide with existing B0/B1 registry. Keep all seeds, split, representation dimension, prompts, route policy, heads, training steps, class weighting, replay count and optimizer consistent inside the matched family. Reuse a common prepared current-task model snapshot for local controlled diagnostics when possible; full continual comparisons still train sequentially from their own state. All versions including negative results retained.
ID	Generator	Coupled JS	Purpose
C0	None / current-only	off	No replay reference
C1	Independent Gaussian, matched effective Kaa/Kbb	off	Marginal replay reference (WAVE-like adaptation, not automatically official WAVE)
C2	Independent Gaussian, same marginals	on	Isolate benefit of coupling loss without joint dependence
C3	True paired conditional	off	Additive-loss null control
C4	True paired conditional	on	Primary JCLR-CRE
C5	Same C4 generated samples, b shuffled within class	on	Crucial pairing control, exact draw-set marginal preservation
C6	Same C4 draw set, within-class shuffle	off	Empirical null sanity check; compare C3
C7	Independent low-rank/diagonal Gaussian with explicit byte budget	on/off specified	Memory-efficiency controls; same representation dimensions
C8	Ridge/analytic classifier from aggregate moments	n/a or matched router objective	Does synthesis add value beyond analytic statistics? Explicitly identify method and solver, not claim equivalence to full RanPAC
C9	Task-pooled independent covariance	on/off specified	WAVE++-inspired covariance-sharing control, not official reproduction


For C1/C2, derive marginals from the same regularized effective joint matrix, NOT by separately optimizing shrinkage. For C5/C6, generate a reproducible per-class ephemeral draw set and permute b within class; at the task boundary discard it. Match batch composition/order as closely as feasible; explain why finite mini-batch optimization may differ even with the additive expected-loss null. Use C4 vs C2 to distinguish joint generator from JS alone, C4 vs C5 to isolate paired dependence, C4 vs C3 to test coupled objective, C3 vs C1 and C6 to validate null; report all four comparisons, not only against weakest baseline.

Byte fairness: independent marginals naturally use fewer unique parameters. C1–C6 are shape/marginal/compute-matched mechanism controls; if using identical full-bank serialization for a padded independent control, report both allocated bytes and information-bearing bytes. Do NOT call this a true equal-information budget. Add a separate byte-budget comparison with best feasible independent low-rank/full or higher-capacity marginal estimator at a declared shared cap. Keep representation dimension and head architecture equal where possible; if changing dimension, label it a separate trade-off experiment. Include projection and persistent prompt/route state in actual total memory. Report quality/bytes and quality/time, not just accuracy.
Phase 1 — T1/T2 mechanism diagnostics
- Run projection fidelity and covariance tests on current train/dev; compare full-d head and p=64/128 (or existing locked dimensions). Record effective rank, condition number pre/post shrinkage, cross-covariance singular spectrum, norm and cosine distributions, covariance reconstruction error, and correction magnitudes. In low sample size, large in-sample correlation can be spurious; use held-out current dev and shuffled null, not in-sample spectrum alone.
- For current dev pairs, compare prediction b_hat=mu_b+B(a-mu_a) against class mean only, report MSE and out-of-sample improvement, class-conditional cross-correlation and optional comparable Gaussian NLL. Class labels here are used only for diagnostics, not inference. Evaluate class-balanced averages and per-class dispersion. Do not select using test sets.
- T1 has one task route: JS over one route is identically zero, so T1 cannot prove route-alignment benefit. Use T1 for distribution/numerical tests and T2+ for coupled objective. T1/T2 seed 2021 is debug only; no significance claim.
- Run tiny C1–C6 ablation on T1/T2 and inspect true-paired vs shuffled/independent controls. Predeclare what would count as evidence (direction, consistency, practical margin chosen from current-dev or prior work, not test). If dependency is weak or projection harms features, investigate one predeclared alternative p or regularizer; if still no signal, report stop/negative result, do not pile on unrelated modules.
DoD: evidence table, plots/JSON, numerical verification, held-out diagnostics, explicit pass/inconclusive/fail for H1; no full-scale launch merely because C4 code runs.
Phase 2 — T1–T3 end-to-end
- Run actual frozen BERT + prompt + router + head with current-only updates, full CIL eval, oracle diagnostic and C1–C6 controls. Include one no-replay and analytic reference if available.
- Record route accuracy, relation accuracy under predicted and oracle routes, route–classifier JS on real eval features, route confusion, old/new accuracy, margin/weight-norm/bias skew, ECE/NLL; eval diagnostics are reporting-only. Verify stats versions and no historical features. Record timing and T4 peak memory.
- Use fixed dev-only selection rule and identical tuning budget; if current-dev cannot assess forgetting, use preregistered config instead of old-test selection. If early test metrics are inspected, do not use them to change the final confirmatory configuration; if design changes after test inspection, label subsequent results exploratory, not independent confirmation.
Gate: I02/I03, protocol and memory checks, coupled-mechanism evidence and documented uncertainty. If inconclusive, keep claims exploratory and ask researcher to review before costly full runs. If no paired advantage and no route-alignment improvement under controlled comparisons, reject H1 for this configuration.
Phase 3 — Full 10-task evaluation (only after gates)
Order: FewRel 100-shot debug seed → FewRel full → TACRED capped 100-shot/full after actual split lock → five paired seeds for locked final configs. Do not use debug results as independent replications if used for development. Preserve all seeds and failure logs. Exact official WAVE/WAVE++ comparisons use pinned code/commit and verified evaluation; if protocol incompatible, rerun with documented adaptation or report literature values separately. Add HiDe-Prompt, SLCA, RanPAC, FeCAM/AdaGauss or existing comparators only when fair and feasible; audit raw-memory compliance. M>0 methods and CPL-style text generation may appear only in separately labelled historical literature tables, never in proposed training or same strict-M=0 claim. Do not claim every existing baseline was implemented or reproduced without evidence.
Phase 4 — Optional hierarchical routing / drift extension
Only after C4 mechanism is supported: integrate existing DynaTree-CRE if available, preserve frozen flat version, freeze tree for MVP or version mapping when topology changes, compare flat vs tree with same generator and JS; then separately test transport. No mixing both changes into one unexplained improvement. Track prompt inheritance, task-agnostic route, leaf-to-ancestor posterior aggregation and old-stat versioning. If topology changes, define class-to-route remapping without true labels at inference and avoid reusing incompatible logits. If JCLR premise fails, report and propose alternate direction from research brief; do not automatically switch to SHPC/RDT without researcher decision.
9. Evaluation contract and metrics
After task t, A[t,j] is accuracy on held-out test task j, j<=t, using predicted route and argmax over every seen relation. Store upper triangle as null, not zero. Use 1-based or 0-based indices consistently and document. Define:
- a_t = mean_j<=t A[t,j] (macro-task accuracy), micro_t = sum_j n_j A[t,j]/sum_j n_j, report both.
- Final = a_10; AIA = mean_t a_t.
- F_t = mean_j<t (max_{k=j..t-1} A[k,j] - A[t,j]); F_1 undefined/null or explicitly declared convention; do not silently clip negative values.
- Class macro-F1, per-class/old/new accuracy, old-new gap, route accuracy, oracle-route gap (same model, not universal upper bound), route/classifier disagreement, JS, NLL, ECE with specified bins, classifier weight norms and logits/margins. TACRED positive-only accuracy/F1 not identical to official original TACRED micro-F1 with no_relation.
- All metrics computed on untouched evaluation state; save denominators and correct counts. Do not store old per-example test representations/logits in training artifacts. Aggregate reporting artifacts sufficient.
- Across seeds: mean/std (define ddof), paired per-seed differences C4-C2/C5/C3, confidence interval or transparent small-sample uncertainty, no single-seed significance. Predeclare final macro-task accuracy and AIA as primary; route alignment, forgetting, calibration, memory and time secondary. Record failed runs, avoid post hoc cherry-picking.
10. Required artifacts and agent workflow
Reuse existing artifact convention where available. Each run has unique immutable run ID, resolved config, git/dataset/seed hashes and environment manifest. Save task accuracy matrix CSV/JSON, metrics per task, stats diagnostics, aggregate bank bytes, model-state bytes, GPU/time logs, checkpoints and resume metadata. Do not store raw sentences or old per-instance features in checkpoints, logs, plots, experiment trackers or temp dirs. Persist only aggregate diagnostics and permitted model/optimizer state. Explicitly distinguish benchmark manifests (split IDs/hashes, not replay inputs) from method memory.

Required documents (actual names may follow repository conventions):
1. JCLR_REPOSITORY_AUDIT.md: paths, existing capabilities, conflicts, gaps, exact evidence, novelty blockers.
2. JCLR_PROTOCOL.md + machine-readable manifest: task/split/seed/metrics/data access contract.
3. JCLR_DESIGN.md: equations, shape table, extraction policy, versioning, training sequence, data flow, invariants, rejected alternatives.
4. JCLR_EXPERIMENT_PLAN.md: C0–C9, tuning budget, hypothesis and falsification criteria, seed and GPU budget, stage gates.
5. JCLR_CHECKLIST.md: one checkbox per acceptance criterion, status NOT STARTED/IN PROGRESS/PASS/FAIL/BLOCKED, actual evidence path/command, no marking pass without evidence.
6. JCLR_DECISIONS.md: ADRs, assumptions, deviations from prompt, unresolved conflicts and owner decision needed.
7. JCLR_PROGRESS.md + final research report: changes, actual tests, results (or NOT RUN), error logs, remaining blockers, reproduction commands tested, next bounded action.
At the end of each phase provide a short summary with changed files, evidence/test output, gates passed/blocked, risks, next phase. Review diff independently, run existing relevant regression suites, preserve baseline artifacts. Check git status and list only intended modifications. Do not commit/push or delete prior results unless explicitly authorized. Save actual reproduction commands (CLI entrypoint and args validated by running help or smoke), not invented paths. Include how to resume at task boundary and how to reproduce each ablation from config.
11. Global Definition of Done
- [ ] Two provided research files read; repository and closest baseline audit complete, unresolved novelty items explicit.
- [ ] Actual 10-task benchmark split and counts locked (or blocked, clearly restricting work to fixtures).
- [ ] Existing Track A and baselines remain unchanged or explicitly versioned; no regression.
- [ ] Stable q/z extraction, frozen projection, coherent joint stats, conditional sampler, route/class alignment and trainer integrated into existing architecture.
- [ ] Effective covariance and sampled cross-block verified, paired vs independent/shuffled controls preserve marginals, no-coupling sanity checks pass.
- [ ] Primary inference uses no ground-truth route and all seen relation logits; evaluator cannot train or tune.
- [ ] M_raw=0 and no stored historical instance features/logits; checkpoint schema and loader guard validated; exact statistical memory bytes reported.
- [ ] U01–U19/I01 pass; real smoke and hardware tests marked with actual status; full experiment gated on evidence.
- [ ] T1–T2 diagnostic, T1–T3 ablation, and main multi-seed results completed only if respective phase authorized and prerequisites pass; blocked/not-run not misrepresented as success.
- [ ] T4 feasibility measured before claim; actual peak reserved, allocated, wall time and resume evidence logged.
- [ ] C4 vs C2/C5/C3 reported; all runs, negative results and uncertainty included; novelty remains hypothesis until verified literature/code audit and empirical evidence support it.
- [ ] Reproducibility docs, configs, tests and checkpoints with correct paths; self-critique on leakage, fairness, covariance, route mismatch, projection loss and remaining literature gaps.
12. Start instruction
Start with Phase 0 only as your first concrete action: inspect the repository and the available files, create audit/protocol/design/experiment-plan drafts and map the real source paths. Then implement minimal numerical/statistical components test-first and run permitted CPU tests; proceed through gated stages only when prerequisites are satisfied. If the repository is incomplete, deliver useful synthetic fixtures and implementation within verified paths, list missing files/data and do not fabricate baseline integration. Never replace research verification with a polished summary. At completion, give the researcher a concise report with exact changed files, test commands/results, decisions, blockers and the next experiment ready to execute.
