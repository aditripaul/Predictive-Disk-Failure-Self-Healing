# Git SHA mapping

The history from commit `3be56dd` onward was rewritten, and later commits from the
`muj` remote are cherry-picked onto this history. Commit SHAs cited in run records
(for example `data/audit/test_access_log.jsonl`, frozen-run reports,
`data/audit/*` tables) and in the docs can refer to the pre-rewrite or `muj`
history. Look them up here to find the equivalent commit in the current history.
Commits before `3be56dd` are unchanged.

The Subject column shows the subject in the current history. For rewritten merge
commits, and for `556458f`, it differs from the old commit's subject.

| Old SHA | New SHA | Subject |
|---|---|---|
| `3be56dda1d4ed9006354a81d03f09c5c74116bc7` | `eb6738902d944dbfc9b15d3d4b0e9778bee7a417` | Merge agent fleet runs, point-in-time evaluation and the LSTM comparison |
| `98359c8e723c33ba0d3f7a3d0418f599d66b0c99` | `93149a7c212c915ff65768da9811d0503ec4465b` | Fleet scoring: keep raw scores (calibration change not adopted) |
| `b2d64590b8635275f2add90ec0bbb2c0bb80ff19` | `f351b0c8643491ddd83f1b0619f41fb8be65005d` | Merged approach: survival and sequence models, ensembles, agent-fleet options |
| `a950e83f858401552af36c9c54e578cb3d50793c` | `9758c4e1726cdd31040b3e56598abeb85b22354a` | Make is_unbalance experiment variants actually use is_unbalance |
| `117542a7c2321643f016733b96288814d2fb2a15` | `fae0646287925dbd053a17a90b593dfa5d18c7a7` | Fail loudly when a two-stage run's second stage cannot be loaded |
| `39a05115c134ee4552f85c3d7a44d1819d5c2263` | `785ccf08964c585ff91b0e08bbe228a3c8cd2fa4` | docs: freeze the quarter-aligned run 839d92bc (runbook 1.1.1) |
| `6c04d5146f87b6e54a777567f41ef399c062c459` | `e2a1036b7a7a3377ebbdd2e44911a0054c0a5fab` | Add the frozen run 839d92bc bundle |
| `08397dc0369b67041102667209359103a9d73c22` | `f2b2fe2f04226afcbffef1e650851be7d3530e46` | train-merged: --tag output names, MLflow run, saved AFT/Cox boosters |
| `56b78d6d7e93648b06744e3d43d2b78167fb3783` | `9e38dbe5b9fb398613de4ec458982c1f1ddb6b89` | Add MERGED_TAG and refuse to overwrite existing run outputs |
| `25801da1714ecbad0a0d0c7c5e170bb79eabf169` | `be4b87f136a2d2b55b27eeb8d0a560292345af4b` | tests: send test-split access records to a temporary log |
| `56533e69a06bdc9280d64b1a2408f5d45718473f` | `662addf22619f323e463ba2259cb9653e3000015` | train: --tag so a run's outputs do not replace another's |
| `83a069ac8efc2e0be478e64101799f7a380f9efb` | `ab32ec980486f00672e10536597a0ce4d4ac7d8b` | Fix tagged merged scores in agent-fleet; tidy guard tests; document tags |
| `f50db7835a3160a99a995a8bb310491b23d9e3fe` | `80103117385d6a5b95be82e1068f155d1005eb67` | Merge train-merged run tags, MLflow logging and an overwrite guard |
| `e465403743cb36e0bea2092ce257b3c1a7b554a9` | `6ee3ce56317d67c25c717a9a6ddafb279dc0241a` | train-merged: check every score input before training anything |
| `d72bbd30546440efa5f227560c29e4a6ab8c11c5` | `79f3a74f938b4629bee21ee32e193317dd1c8a23` | Freeze the merged-approach run fb58d957 (runbook 1.1.2) |
| `451befd825d0f22862624f75de098b34310f4fb6` | `58a5df776a0d3b5714f6a03a88e930658fc5e6b0` | Pack the frozen run's score table for git; add pack/unpack make targets |
| `35b19607773fe16fb52e65911d406ec985368b43` | `009ec4544d60762eb449dde60fe52e12c2bf5f33` | Add make train-all: LightGBM, LSTM, TCN and train-merged under one tag |
| `f16b7ea31f01d0b44db769739a034e86ac2c0c4b` | `20ae9c8c3135151412de745c90f21f9390af45c2` | Merge the frozen merged-approach run fb58d957 and make train-all |
| `afd577733bc88ccc3d2c39ab0ff0832159f41083` | `205f3195b3f608bbb48beef3f831c51bd217dd72` | Agent loop per model of a train-merged run, and the result tables |
| `8af20a27c9d5ebe72ac16ee21ec46b43e86f6079` | `4766bed4d0f7333b52a2a62e912f71eee5c22d11` | Drop the (agent) suffix from the blend label in the results tables |
| `013cd6332905d9c687e50990ba6a01a3610bf6f0` | `98f22ff733734be2a314d405587f4847b7a85e72` | Add a validation-only search for the weights of a rank blend |
| `d48c83e3d9c06fef67066f6cf91d523dd4890df4` | `715df2dc73e032a674aef8fa1b297a731faff8d0` | Add a day-by-day replay of a recall-first alerting policy |
| `f4772f3c71d0202b1b3def06c4307463f037f9e1` | `af7ed04400898825ecfc738f6c53de09f0ca9036` | docs: record the current status of every model and blend (runbook 1.1.3) |
| `60e43bb4c950becd9001918ed21f1eb2cf60398b` | `f212a7829395e1e97b5e8f7ae462496333e7219d` | Compare wide Stage 1 nets for the two-stage cascade |
| `bfbe5908c2def26eb5ef2ea17a58909e123f99c3` | `c3daf0f305e02b841e5eec54a6a8b4462ad78701` | docs: add the wide-net cascade results to the status tables (runbook 1.1.3) |
| `8562ae19e3f6858bc2159f2c3d4aa4724e8f5dac` | `feb56b0a4fce21a78da2a58917b5b40185cd8599` | Generate the runbook 1.1.3 status tables from saved outputs |
| `f11beac5aa52a7a6af2e0a1bb83f0a44a1c2da52` | `2956047323f343b0199912a5b6768dbdb4d81e21` | Replace the merged agent fleet audit with the saved agent run outputs |
| `e226bdb1c56cea1405c6425d90189c836b0eef77` | `8ca5124c72c83d2e6d453fe307ac83b3c2a9ffae` | Add Q3 2026 to the Backblaze download list (ingest cap unchanged) |
| `5a93d864279acd94d99225338b1b50e849042c2c` | `f9867cff8464cbf36ceb499a833cb050936f5fbc` | Ingest Q3 2026 as the sealed split without moving earlier data |
| `f8bab86cdca5b559832d3125f0e0169a2d5a7e0b` | `94501a285fd26ebba84b9fc686c22a4fffc9466a` | Compute fleet-wide feature statistics on pre-sealed rows only |
| `edeb1b3cfc16ff48f4be581fe9959b579b5656cc` | `46bac80730e6396440ce6c9b12dc6cfcad86036e` | Train on Q1+Q2 2026 and test on Q3 2026, with figures per split |
| `b81a0ff4d86668199e3ea9d3c63ca0f07df7227c` | `6129dde73f3c247c18051bc528a5c746b08f45f8` | Retire the frozen model of record and drop its run id from the docs |
| `9dbadd84884829b5faa93f91c4f211e55d44a6e9` | `90e9006c330a63891569af030b63b2d3884e8d49` | Remove the retired model-of-record section from the runbook |
| `f950556986cdaea961e05c8e1e8ccc005dc0032c` | `80435b08109c869dd53169f3ba7a265d3da4d0df` | Compare label horizons on the same drives, matched on false-alarm rate |
| `e78c0d9112be261fbf1ccc097b36eee2d058dcd0` | `32d656fde20d0169872a34200a8f960cfe746df9` | Compare survival Stage 2 models in the cascade experiment |
| `6c61e35f1f8e4d4e35f4f4d1e21c335645f062ac` | `bde6ec2bd10618e35f5f36724ea958ee4a1a3e14` | Merge feat/q3-stage2: horizon comparison and survival Stage 2 |
| `3bfe60950fe71e749bb87e75128c0aa4dacef869` | `2a60ef54f7f412954d871a0c19fcd444dab10ec8` | Remove the Q4 2026 references |
| `e4e63250f4b69aaf1ad9135a537415a0decebc40` | `4345664028e4080d749fd29ab632bce4426de742` | Add the frozen bundles of the Q1+Q2 -> Q3 runs (30, 44 and 60 days) |
| `e60db0d898f2ac02d211e5fbf6ec009888e78fd7` | `26be96ad70ddc9c71f81de8bef00d2b764bdbc54` | Report the Q1+Q2 -> Q3 runs: horizons, cascade and survival Stage 2 |
| `db5eca3573b84926cdf5b959121926662e40d138` | `9981b12b48ccc7e677a5ccad95690cdf34fb66f2` | Update the docs for the Q1+Q2 -> Q3 findings (runbook 1.1.4) |
| `0f7b251f1abc35a70738eca7459dc25714503c72` | `c5d72e30ab489c93e1f95e2dca46fe8107a9b19b` | Embed the frozen runs' precision-recall and confusion plots in the runbook |
| `5a35f625722586f4cd84ff035d729253af6c8055` | `76ad12c08f23344e9fc4bd613f05d2cbf9c61276` | Add the cascade and horizon-comparison plots to the runbook |
| `1dc6a6cc99b687a34d1a6a871228a205f178b2df` | `4fb351a266c38941a91cd3d0252967e1d02d5522` | Track the results of the Q1+Q2 -> Q3 runs under data/audit |
| `0513ce574ed113202926ad1df804742429937721` | `044ee8025a1a40ca1f3f4f9c52eed228c104f62a` | Document data/audit and note that the Q3 run results are committed |
| `a73544a27c261ac765d0fc8e35f5ed7371103e90` | `ef5fb83a160811eb01568f2cc6afdae2668447d6` | Merge the Q1+Q2 -> Q3 2026 runs: horizons, survival Stage 2, cascade |
| `630b432e1d9a549b0dfb2a9c90528f918484bfbe` | `c31ea2b8efa1163bd93ec7c4e8bd17383e71de21` | Describe the frozen runs |
| `f2e18057a68879f35955ebed1b503320faef2771` | `c0699a362fe27326d61a298492025bf0a695b882` | Describe the current model c459046e in frozen_runs/README.md |
| `42c2a893e055d84558c7bf8d15c0f50bd8a24edb` | `a41f0cf1720995b6d9dced3f70b67bade2a91210` | Deep dive into the 30-day Q3 run; map the evidence folders in the runbook |
| `8dcca9bc81d0b607ea200700e662fd160d27d48d` | `8b5c1391c0f9d6b3f0d9bd4d8a0e3a7327e6ed64` | Cluster-based action policy: method, rule and tooling; list the Q3 commands |
| `7e1cb64adcfd7d7b06a6d076bbc027bcd5897591` | `2077976f362dad6b544c388a3f5dcb232a075a64` | Cluster action policy: results, decision and tracked outputs |
| `7055fafae1abbd59c4511d0bef9173937b69d11d` | `582b4058c45e2c90db67a42ee24cf42d2c1fee26` | Stacked Stage 2 (LightGBM + Cox): method, runs on Q3 and verdict |
| `9a3cd7e940815fb8596230d02fbf661a9bf5f827` | `6f355cd2cfbae96824955570ecf12d1e5347de55` | Move the stacked Stage 2 section to follow Section 1.1.4 |
| `cfa917a4460b09bca29a3a152c0ba953154c82c5` | `cdb8d18601d8e861e31220fb3e11a25a36f0abe7` | Stacked Stage 2: both-axes verdict, figures, frozen run ids; track the outputs |
| `a6222fc13f22033faf4b855b0c8e0244c6106898` | `a8d6d39c50b0fc940b5e612d5cf1e97fa892d2e7` | Track data/audit in full: drop its ignore rules |
| `508ac311e212c06e1c484d4ded57378858586aa3` | `167dbcc3b56a3d8459253a9dd28648c6201ce091` | Track audit logs that have no absolute paths; keep the others local |
| `bb65cd09bcc45fce3b6d06467c12c817878c8230` | `069c8ef9d89b02c034ade0215346a411559136fe` | Refuse commits that add an absolute path |
| `149938622d13de8c6b08cbe6b1c612c44af1407b` | `9754d99e133165ac19a3cb04fc6e46805cd07851` | Runbook 1.1.4a: drop an unsupported plot claim, add a matched-budget figure |
| `35ec8c96c8106798367872a2b3305d457d2f7dc8` | `adc96b781fb5a0864dab4908766047600a1dcaaf` | Merge the stacked Stage 2, cluster action policy and absolute-path check |
| `22e22cc85213d174773df064101e3f00df6926c2` | `fe3db3363eca819f1e638939e171a1e531e50ed7` | Report: centre the two-stage cascade; sync docs with the Q3 results |
| `f51d5f484da6d4529c0cb503eac6a1ed35ddae91` | `b8c6abc2512ea8a8b07df7432e3ae6ff568f820b` | Merge the report update for the Q3 results |
| `a593f1d5536b1bbd58424e795b7ee374f9866077` | `13b45018bda69121cb722d8cd7e6d525536ad7c8` | Design a Knowledge component for the MAPE-K agent and fix its screen rule |
| `d62a0f9480d16e371759cde3701b1319e37576b0` | `bf06648a59f28149b99142b77d036f5039e15901` | Phase S: freeze the stacked Stage 2 as a scorer; add cost-based tiers |
| `681f922659b309bbe9b559bb18ea57f6dbe2586e` | `72f7ae47c5498f0dcf1ecfa0468cab60a039ef78` | Freeze the 60-day stacked Stage 2 as a scorer (frozen_runs/stack_h60_seed0) |
| `e1617a2bae734a0b48fb72925539dc1d3b1a7eab` | `0e51dacaf3e290c0f94f85c7cf778571efba5f0e` | Knowledge-base design: record the screen's measured power (section 9) |
| `74a367fcc2a88ad5412a4da178acebfbcaca5c05` | `f26e0a679caeeffa1c10a2c1a023c6f58f881451` | Knowledge-base design: Amendment 1 to the screen rule, before any screening |
| `a51eb1bad2505246b033a16bc94e603d516a91e3` | `479ca87715bf504ac5c9adc89184c61cfe2c75df` | Phase 0: point-in-time options for validation-only, non-MLflow scorers |
| `47a7e7145cc195d906bc5aa6bd4c27ed1ec3ef2c` | `b70958740abf2b8e8f63927576a78980e0da6500` | Phase 0: make agent-pit-validation, the four-arm validation baseline |
| `089f238c0cf60e0469274f5db2858307fd5ebbd5` | `ff258e8d564dcad726a52ab1b84bb8843a5d0a91` | Phase 0 output: point-in-time validation baseline at 60 days (frozen) |
| `8bfab3d2aa9c948c70104274816472ddaeeb4e50` | `8fb7f7579eba414545c132f4ae02644de5fd052c` | Knowledge-base design: add a running progress log (section 11) |
| `116cf7be1f23b6dd18188dedc459a5f87ea83d50` | `7a53d7f755bb9c1e089a044109e4ea5ceeb8a66f` | Phase 1: the knowledge store (src/agent/knowledge/store.py) |
| `d35275a5cbde8fb4c7ec993b89b0e2e603ec762a` | `a2b1b07a3d3da7f15521c4a7385f7f5018e3ea0f` | Phase 1: knowledge builder, self-checks and command-line tool |
| `a0b77d28c0f1a3179401a26feac0673be64ba1ca` | `9c65f9f9f7086e7a60b4b4949cde388e840a99cb` | Knowledge-base design: progress log after the store, builder and checks |
| `90c12bb048b8157029b7bacf71e4568c7b71a939` | `fadc83b440fb30a10b2f14ffa7abeecb35631012` | Phase 1: wire the knowledge base into the MAPE-K loop (no decision change) |
| `27f8e098c8d64b67f254494d3f4056e7e04fb9e7` | `19a5a441b0b2e5d1b8761da90d66bd72423a27de` | Knowledge store: censoring is not a final outcome |
| `165e9c4611a74edb239c91fca22aff053f55eb63` | `3fe1ff7736ca0ff000e1cd21147733f63993eb10` | Knowledge-base design: progress log after the loop wiring and the censoring fix |
| `a9ba58b95e8f9ebb28b9820e11d382bdc37dd8e2` | `b4141ccb4a41d39e019227926ef02f9ce1355405` | Phase 2: knowledge rules and the pre-registered screen |
| `1266ed55bb7d540459502e304b8f471c1e83ac52` | `10ffc063fb8e980242a65bdf1feca7a722a7f3b1` | Knowledge screen: --describe-tier-rules, a descriptive look outside the verdict |
| `225aa9f4d5171ef81dafdf2a7438c0531d6e87bd` | `1376b1ba5afd3d0607603527061512fcaa7dd1a5` | Knowledge screen: wrap a long line (lint) |
| `c1da11d323913a7a7dbdbaa226343b3863c3fb9c` | `0043d8bf795a21ab68704767b93ccbcaa9c1aba3` | Phases 1-2 output: knowledge store checks and the rule screen (frozen) |
| `c93f6c3d707257aba3ac7bbdf0c556da1e85cdee` | `47a52e9a91a946d091b366b86c7442c9224cf8ad` | Knowledge component: record the results in the runbook, design doc and ADR 0004 |
| `c7cceedfc1b0c6e89e78f7ba73a7fc55dfa2c4b2` | `6c09327384c66bae4960c41fc8ab52f781f5e837` | Knowledge store: pack and unpack it as a tracked gzip; make targets |
| `afe4166a13fe6f14e259e6f8ae1e73b92ef6ac1c` | `a6031ecc5c8076c89f2eb85d4bbba915e8aa0ea2` | Track the knowledge store as a gzip and document how to restore it |
| `793401492a2b3ad374e374d15d472e96ee8320f3` | `946a181543bd44d8abaed3de5802b6143277aa9f` | Write repo-relative paths in logs: scrubber and logging hooks |
| `1c63e9b2c0e2775ca4bec9498b557a00b09fa5eb` | `ca769fd810684574359bbd17ab0b83e03b8e6f15` | Track the run logs under data/audit with repo-relative paths |
| `0f073969ad4af8e6b770c65dcc2238147a990c8f` | `0046c3f3bb4e602856d0c05c844237429a14745a` | Merge the Knowledge component for the MAPE-K agent |
| `ba6936486c196d2d1dbb0dfda15d43f27016528e` | `9f8c5cd8087f4edb9c71a8533db9ec2d742e0736` | Set hysteresis_cycles_required to 1, as ADR 0003 recommends |
| `07fa4e5187247cafbcfe5035d6a9c63573009240` | `e8be841ce7cc78c2c20adb6a68b1093f1b137ba6` | Docs: list the newer docs and ADR 0004 in the README, document the knowledge store and missing make targets, refresh stale model.yaml comments |
| `ec3e0839eff95d344e47a5335ca86c7f6f9cb5df` | `1c5fb63cf5e5f9a804a70aa4822f1a72fba74d44` | Pin Python to 3.12 and cap requires-python below 3.15 |
| `b53a5d0e03485c9ed849aad97097d53662a0b95c` | `591c63df7e42155de7d86a3d8f6c53a2933f25d3` | Docs: date the runbook header 2026-11-07; note that migrate and drain are unreachable in agent.yaml |
| `4891785cacbb472edbb2f4b7e4a35e50db476c31` | `91a9b1e31530f21a1f7c1418159f6bf1909f0a44` | Regenerate uv.lock for the Python < 3.15 cap |
| `3a854b4a2fc1df0b60e9bdf53d60a125d1c1bfdd` | `4abe219bd0f495d77c74f9310a094527105b3e14` | Revise the goal to 68% precision at >= 10% recall on the stacked cascade |
| `20dea193d255494ba6c6a4e6805c6fb23350f633` | `ff883fef94c31528f1e350fe32d1aa42bcfd8ce2` | Document the splits: all windows run, the separation rules, a proposed chronological split |
| `97c4c6c031cd512578c8f8a0b562ad3ae0dcc51e` | `e726308ef72ec87f61feb3b46c8a761ecd55e876` | Opt-in strict separation of train, validation and test |
| `4e37458633a5a9d4fbf5d9df660cc383aa9feec5` | `52d3b47ce31870e3783c7ea5b9d3aeee34d6ffc7` | Switch the config to the chronological split with gaps; adapt consumers; document the run |
| `d7b2888b807cc1d2f6c118512c126fa7427078e9` | `b26eb0be2adb9f511f54917dafa2df4a86dd5cb5` | Make the chronological split run reproducible: make chrono-run, its steps, the figure script |
| `a6d18d698ef50997da01584cc5e2e22ace4e9f36` | `1bc258ef3187ab51bc5121b0f01dd93c5d88f516` | Add the outputs of the chronological split run (2026-11-10) |
| `27f9e550118d984d6935745f2cb8f10610781663` | `ff2acacf921addd9e52c79428d388fc332a106d6` | Runbook 1.1.9: the chronological run's result, discussion and plots |
| `72288947ce340bbb619598ecb4ec9c44c6a7540a` | `4ad856c90e2e52264993667b62b1b5b27bca277f` | Freeze the chronological split run (MLflow 6ea7a5bc, tag chrono_h30) |
| `89a24e6dccd8a8dfd18871bb0f8950ac3745e699` | `a976e6b39c4d0866a693f58832f205da260e6140` | Save the Stage 2 variants and the stack when the experiment runs |
| `b1a80567ec9720e4ea0723ac87076636e16895fe` | `13b543644f1c6832d8e35b3f33b27a2efa5b745e` | Freeze the 30-day stack and its Stage 2 variants on the chronological split |
| `7715c56f0773f8afc9f9eb2da4d12514fd1509be` | `53f3b32f4cbfc66365c2a0d74ee7456abf1316a8` | Track all three seeds' stacks: re-run the Stage 2 experiment with the models saved |
| `dcd1e221adbcc92125d31abf7a31e43a3ff46e70` | `5c717e72c326df3aa66a1c15110695d33268c3cb` | Freeze seeds 1 and 2 of the 30-day stack; the chronological split is built; drop the holdout comparison |
| `a6ac757af97ec4e198b9d8d588b4f9e17f9ebfc7` | `9b344bf7c5891e52255b35c1ef56be694bb7ebe4` | Runbook: embed every tracked figure; 36 were missing |
| `81cc599f1a1f8bc7726beef9c0fbe2a1dd216c5d` | `58c069f6d45eb089014e7d5c5773249ca427af2b` | Runbook 1.1.9: counts for every Stage 2 variant at every recall level |
| `693e74198a45a00313fc88d5355262d7c1875625` | `cd3591b122dba8ecd602ef705fe30316131920a0` | Runbook 1.1.9: bring the section up to date |
| `08929e029cc549bfdd5db53052b2bcd3d69509e8` | `c6c5d4103a398d31389302bceeed94e890bc1bfd` | Project report: add the chronological split run of runbook 1.1.9 |
| `b5231b959ed9f14156162dc9ddd71a5fb149b8e2` | `ec65fdc9ed5fe351fb981f6faa626e7a9bfc063f` | Project report: the current model is the chronological run (runbook 1.1.9) |
| `553770bb11dd21652c2358a87c38337ba5955c26` | `8e0f52dfd3872ff9bb20486174e9dd96955e695e` | Docs: the chronological run (runbook 1.1.9) is the current model everywhere |
| `eb2e873f54b01cc0152ec81f3a4a6a1dd8305077` | `009ecd9bf0dfa76c11f86226fac81b8740fe8512` | Figures: timeline shows only the chronological run (1.1.9); train figures and alt text relinked under docs/figures |
| `dd4b0087b1520c1e7160f0487c341bd0b7409c8d` | `9e3fd43cfa8cf3a9bc632f301c1e987b3e6e6661` | Chronological run: point-in-time baseline and knowledge store (runbook 1.1.9) |
| `31bd31d7ee9289307edb1a8e1cdd0ab9dd8dc33d` | `0761e348d9107f3b49ab9fa9356b45a6b58099d2` | Runbook 1.2 and 1.4 to 1.7: bring up to date with the chronological run |
| `b20ea4103c133972b5f7a452532fc2035657db94` | `9edbaa49667993dfea3988e127c9eb13f789ab7c` | Runbook 1.3: calibration of the current model, with a figure; 1.7 and 1.1.9 corrections |
| `e669a843ff67aa92e7e468f54384af9b94a3f4de` | `14e5353d383afd0574269752fd2c778dc591076f` | Bring the report, runbook and guides up to date with the chronological run |
| `2a809abc5a1eb7da252f22febe9511b7218d2307` | `e0415204542e1e60641f63fec209c238810bddbc` | Cost model inputs and what the lift tiers assume (runbook 1.9) |
| `b5995686eafede2c6d0dbcb172c9d37db71b538f` | `67a99b57cf27af2097dc420588e10154f6ce62d2` | Docs: cost model everywhere it belongs; runbook figures under docs/; 1.9 and report on the frozen chronological run |
| `556458fe877e52dfdeefde94960d054947cbb5d4` | `c0dac3d0d309aa1259d250c0558b943c2f89d569` | Fix mypy error in resolve_cost_ratios: check failure_cost for None before float() |
| `21f607c93384212561f3d75298ddf16502d2e269` | `9a768a9d525faedae9fb2a7f7075994f3857bf74` | Bring docs and configs in line with the chronological run; guard old-split targets |
| `4f757a017e02525907f620ea58f42c102a2230a3` | `ff5d8c17db4ce3d28813382bc02b9fcca3af20cd` | Count demo test looks apart from model-selection looks |
| `7b340375a41ef7d17089d50f86a1658161126457` | `e1f2829426e4c25defc929d922c826e670145a84` | Remove SMART-Z from the pipeline; cross-dataset evaluation out of scope |
| `7279331b18cc9ef8e95c6fe715d7d54ea8f2c124` | `a0b792e643f3ce112c937f0a7423361b73e7ad71` | Atomic, durable guardrail counters: SQLite default, reserve(), drain leases |
| `78153e70669f9ac166b259105edf4364af56151d` | `ada74cc6ddff0d1f3e0c5cfe0b5dca422764a11d` | Approval API: decide each action once, recoverable resumes, review timeout |
| `4fe0038e8b545c181e28405d9b5ca5f8f8cc3dc0` | `9ba46f2c74261e831a45027a7b25c56eb5211730` | Sweep job: review timeouts, resume retries, final trust scores, drift |
| `b35401fc1b36caf9a3bc5478c6132af59a7fb136` | `12223b82f027ed77b9479c146aafb4e7b7ac6eb8` | Measure loop cycle time: 44.0 s against the 300 s target |
| `a379ba3f0a504301195a4c40e9c1c7bdceba15cb` | `d32fe4ba331a416bb5bb8ff24cf9e98ec2127f86` | Measure trust-score separation on validation decisions: AUROC 0.682 |
| `300ce3c12f26d8a261076a37303851c7f084405c` | `b332708825eaeb5118f5739baba32bd5154f0e81` | Q3 2026 replay demo: the agent day by day on real failures, in Streamlit |
| `4c9bebc4338c8bb1c78ea68a99c475a6374f9c0a` | `445233cc57c5d4062b22cc9a23f24582fbc53023` | Count demo callers as demo looks even when their entries say selection |
| `127252ea501d10973ae462153a6f9cd95e56c905` | `5c50d76663eeb4b41537e5fc0c21ae68d0525d9a` | Prepare the fresh Q4 2026 test: pinned model, fresh split, pre-registration |
| `950d7feca60db22afd0aa6589abfd9c34a41642a` | `3c7ac6105ac90ccaff18eaf32d441e442c97b12d` | Report: the Q4 2026 fresh test is prepared, not run (ADR 0008) |
| `1b8220c76e68c019dd2a256574c113589fe90d99` | `5c051746f867cd4628f9d33beabadeb7a975e06c` | Docs: current results, trust-score separation, pinning and the fresh test |
| `5f85c000db173bb20481146ab653bfe4c3bde45a` | `832fcee115649ed601ecbce145a9a16b54e9d1a7` | Format seven modules with ruff (layout only; syntax trees unchanged) |
| `351f79ad941d4cd267841997962503a6fb999629` | `e09a760a8abaa12b2171e7d443f1a40fab2dd47c` | README: end the make-targets table before its footnote; group the audit endpoints |
| `34ff3ebff2e38803ad32d9ca48f299644e77bf57` | `c0dac3d0d309aa1259d250c0558b943c2f89d569` | Fix mypy error in resolve_cost_ratios: check failure_cost for None before float() |
| `1e60848f4283658a1f4d76e91b8eb2af1c8c014a` | `4c2bb5a749329fc0bd2363f8caddc15de514b038` | Replay demo: presenter's guide, README section, story steps one moment at a time |
| `52c3a607a51bf4102ad81316d1ce8dc939b86a5e` | `42a6b541fc09dd690e3a70f4c7ce9c10cc0bc522` | Tests: restore __main__ after each test so spawned processes don't re-run demo pages |
| `ee973ef03f3cdee5ea02021cc381f46346f7a4c8` | `29644146b3c58e6c05ecafad413aa05185d4dc59` | Replay demo: model panel, one-screen layout, hover scores on the fleet map |

## Twins on `main`

`main` holds a second copy of these commits. The table above gives the `adi_dev` one.

| Old SHA | SHA on `main` | Subject |
|---|---|---|
| `ba6936486c196d2d1dbb0dfda15d43f27016528e` | `41a0f5c30e9e21391217243b97865bfcd3a738ea` | Set hysteresis_cycles_required to 1, as ADR 0003 recommends |
| `07fa4e5187247cafbcfe5035d6a9c63573009240` | `92e84eef5fb2f7451a87ba767ebff8496c663f4b` | Docs: list the newer docs and ADR 0004 in the README, document the knowledge store and missing make targets, refresh stale model.yaml comments |
| `ec3e0839eff95d344e47a5335ca86c7f6f9cb5df` | `af7697f6b762c2cbc7f0ea0072e35d8e8a940ae7` | Pin Python to 3.12 and cap requires-python below 3.15 |
| `b53a5d0e03485c9ed849aad97097d53662a0b95c` | `539d40926fb6c9c9890cbdc9b5e28614d4aef55b` | Docs: date the runbook header 2026-11-07; note that migrate and drain are unreachable in agent.yaml |
| `4891785cacbb472edbb2f4b7e4a35e50db476c31` | `6e955105c26c649e7dbba9e118fb866b5cefa492` | Regenerate uv.lock for the Python < 3.15 cap |
| `3a854b4a2fc1df0b60e9bdf53d60a125d1c1bfdd` | `2ae0b251f84d8978232fadbdb6529427e5ba5b89` | Revise the goal to 68% precision at >= 10% recall on the stacked cascade |
| `20dea193d255494ba6c6a4e6805c6fb23350f633` | `22fa6b72fc242b55db25e0de3a5cbbd86fde6470` | Document the splits: all windows run, the separation rules, a proposed chronological split |
| `97c4c6c031cd512578c8f8a0b562ad3ae0dcc51e` | `250b2fa7cc0bc97ad145e5232950f65c36e91a82` | Opt-in strict separation of train, validation and test |
| `4e37458633a5a9d4fbf5d9df660cc383aa9feec5` | `210bd457e7964e9acee18554f801461b90b74a9d` | Switch the config to the chronological split with gaps; adapt consumers; document the run |
| `d7b2888b807cc1d2f6c118512c126fa7427078e9` | `d94b0c3ea79943af764715156958cf7b8f37e3f4` | Make the chronological split run reproducible: make chrono-run, its steps, the figure script |
| `a6d18d698ef50997da01584cc5e2e22ace4e9f36` | `c2c361b072b925ad5d4b1882db1b6ecfb9a4eafb` | Add the outputs of the chronological split run (2026-11-10) |
| `27f9e550118d984d6935745f2cb8f10610781663` | `903512925c9761c2d5448eaecd5679ecc8dce02b` | Runbook 1.1.9: the chronological run's result, discussion and plots |
| `72288947ce340bbb619598ecb4ec9c44c6a7540a` | `1919622c1794fca0d7c928efdc8a0818806e5b04` | Freeze the chronological split run (MLflow 6ea7a5bc, tag chrono_h30) |
| `89a24e6dccd8a8dfd18871bb0f8950ac3745e699` | `7c70c5ecd01154cc4d18c8a50012191f14ea9f34` | Save the Stage 2 variants and the stack when the experiment runs |
| `b1a80567ec9720e4ea0723ac87076636e16895fe` | `5c6b58c92317b4f13674df0627e8b1b348a1a16d` | Freeze the 30-day stack and its Stage 2 variants on the chronological split |
| `7715c56f0773f8afc9f9eb2da4d12514fd1509be` | `d2c7b566ffdf4b47c1b43774bc4e55794fe5f4a8` | Track all three seeds' stacks: re-run the Stage 2 experiment with the models saved |
| `dcd1e221adbcc92125d31abf7a31e43a3ff46e70` | `7b345e500bf8ee421160b11f87e13cbf2ff038bc` | Freeze seeds 1 and 2 of the 30-day stack; the chronological split is built; drop the holdout comparison |
| `a6ac757af97ec4e198b9d8d588b4f9e17f9ebfc7` | `697bcd1e010036a213fadca80af2ecf9d733e78d` | Runbook: embed every tracked figure; 36 were missing |
| `81cc599f1a1f8bc7726beef9c0fbe2a1dd216c5d` | `5cb9c6acea7a6e4107a790d8b92ba702f97cf559` | Runbook 1.1.9: counts for every Stage 2 variant at every recall level |
| `693e74198a45a00313fc88d5355262d7c1875625` | `48d2d45ebf105cd3312e74d2d99c91812060a55a` | Runbook 1.1.9: bring the section up to date |
| `08929e029cc549bfdd5db53052b2bcd3d69509e8` | `7c5bd97208a905fd79080e7b9275394e48dcb4e4` | Project report: add the chronological split run of runbook 1.1.9 |
| `b5231b959ed9f14156162dc9ddd71a5fb149b8e2` | `9ee98b373fdd6b13e5921ba069c78bdaa2c0cbde` | Project report: the current model is the chronological run (runbook 1.1.9) |
| `553770bb11dd21652c2358a87c38337ba5955c26` | `c767d2818bc71a0a7ef0a238a022cb1a9cd0de09` | Docs: the chronological run (runbook 1.1.9) is the current model everywhere |
| `eb2e873f54b01cc0152ec81f3a4a6a1dd8305077` | `9568bc4f7929cf5a8dc414fbf4c618e06b311477` | Figures: timeline shows only the chronological run (1.1.9); train figures and alt text relinked under docs/figures |
| `dd4b0087b1520c1e7160f0487c341bd0b7409c8d` | `fea3d0a5a3ac47710a52102742eb1e76784520d1` | Chronological run: point-in-time baseline and knowledge store (runbook 1.1.9) |
| `31bd31d7ee9289307edb1a8e1cdd0ab9dd8dc33d` | `6aab9ab8a9d765ebabd7748976f3b238d49f7087` | Runbook 1.2 and 1.4 to 1.7: bring up to date with the chronological run |
| `b20ea4103c133972b5f7a452532fc2035657db94` | `19295f2f73233e1d4f8930f6e89e2bf88f77de10` | Runbook 1.3: calibration of the current model, with a figure; 1.7 and 1.1.9 corrections |
| `e669a843ff67aa92e7e468f54384af9b94a3f4de` | `34786ecafd73f24e802841dfee2a37dc7518258b` | Bring the report, runbook and guides up to date with the chronological run |
| `2a809abc5a1eb7da252f22febe9511b7218d2307` | `0da04e9784ee4d43c886395b0ceb9bea3e46793c` | Cost model inputs and what the lift tiers assume (runbook 1.9) |
| `b5995686eafede2c6d0dbcb172c9d37db71b538f` | `d177150b6025da61e77100ceec7f643600d4b110` | Docs: cost model everywhere it belongs; runbook figures under docs/; 1.9 and report on the frozen chronological run |
| `556458fe877e52dfdeefde94960d054947cbb5d4` | `6a1fff93ee56e90ed67fa3f8cc701af97a945a16` | Narrow failure_cost for mypy in resolve_cost_ratios |
| `21f607c93384212561f3d75298ddf16502d2e269` | `faef619c1115ee7090301dabb6bc18e7789f2983` | Bring docs and configs in line with the chronological run; guard old-split targets |
| `4f757a017e02525907f620ea58f42c102a2230a3` | `af88f5b0cd5724d0bd60406129ea100b8001f5cf` | Count demo test looks apart from model-selection looks |
| `7b340375a41ef7d17089d50f86a1658161126457` | `26c27df4c814d2b4f0019da71514bfecd3a7504a` | Remove SMART-Z from the pipeline; cross-dataset evaluation out of scope |
| `7279331b18cc9ef8e95c6fe715d7d54ea8f2c124` | `e0137e157114c597c0775429b99fcfb2f695e230` | Atomic, durable guardrail counters: SQLite default, reserve(), drain leases |
| `78153e70669f9ac166b259105edf4364af56151d` | `a9be3b7d4f8aaeadf1556c2c229580c9b8085e8a` | Approval API: decide each action once, recoverable resumes, review timeout |
| `4fe0038e8b545c181e28405d9b5ca5f8f8cc3dc0` | `e013de2a4bc4c947218efd3001fc27be6077abe5` | Sweep job: review timeouts, resume retries, final trust scores, drift |
| `b35401fc1b36caf9a3bc5478c6132af59a7fb136` | `3d12476515933d32624899568b73203ce5501c05` | Measure loop cycle time: 44.0 s against the 300 s target |
| `a379ba3f0a504301195a4c40e9c1c7bdceba15cb` | `494d276048a8da96109746b54d3facea4bd33ffc` | Measure trust-score separation on validation decisions: AUROC 0.682 |
| `300ce3c12f26d8a261076a37303851c7f084405c` | `7646aedcbe69bbb60582162cc48b7d940ced8cea` | Q3 2026 replay demo: the agent day by day on real failures, in Streamlit |
| `4c9bebc4338c8bb1c78ea68a99c475a6374f9c0a` | `2e0986a664e0377b6beda8a78b3656193358c35a` | Count demo callers as demo looks even when their entries say selection |
| `127252ea501d10973ae462153a6f9cd95e56c905` | `0ba9d1225a2738df3e0b0f3844413b498ee1122d` | Prepare the fresh Q4 2026 test: pinned model, fresh split, pre-registration |
| `950d7feca60db22afd0aa6589abfd9c34a41642a` | `3ff7948f78fe73cc8a232eaa1808e37781975f26` | Report: the Q4 2026 fresh test is prepared, not run (ADR 0008) |
| `1b8220c76e68c019dd2a256574c113589fe90d99` | `5090689e8a1ebf3fb7beddc66187957ac79a9311` | Docs: current results, trust-score separation, pinning and the fresh test |
| `5f85c000db173bb20481146ab653bfe4c3bde45a` | `9f50c2d215e5f44d07e243b72fb2cb93634fb6f7` | Format seven modules with ruff (layout only; syntax trees unchanged) |
| `351f79ad941d4cd267841997962503a6fb999629` | `e5b391ceea30e3807576a98ced40e81c9c2507ce` | README: end the make-targets table before its footnote; group the audit endpoints |
| `1e60848f4283658a1f4d76e91b8eb2af1c8c014a` | `36a1a7eca361a0c230433a33bf38925159bd55d3` | Replay demo: presenter's guide, README section, story steps one moment at a time |
| `52c3a607a51bf4102ad81316d1ce8dc939b86a5e` | `5b4abebcaaad63b9d69350f33c20faedfb191650` | Tests: restore __main__ after each test so spawned processes don't re-run demo pages |
| `ee973ef03f3cdee5ea02021cc381f46346f7a4c8` | `3a38f1156402f99abac16df47e4b7915bf16793a` | Replay demo: model panel, one-screen layout, hover scores on the fleet map |

The `muj` merge `411ea3db68f2f5d930f94ac7448c80514c3afabb` has the same files as `ee973ef`
and was not copied.
