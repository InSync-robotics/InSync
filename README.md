<h1 align="center"><img src="assets/wordmark.png" width="250" alt="InSync"></h1>

<h3 align="center">Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2612.04415"><img src="https://img.shields.io/badge/arXiv-2612.04415-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv:2612.04415"></a>
  <a href="https://InSync-robotics.github.io"><img src="https://img.shields.io/badge/Project_Page-E8692D?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://huggingface.co/insync-robotics"><img src="https://img.shields.io/badge/Models_%26_Data-FCD022?style=for-the-badge&logo=huggingface&logoColor=000" alt="Models and data on Hugging Face"></a>
  <br>
  <a href="https://paperswithcode.co/api/v1/papers/2612.04415/leaderboard-badge-link?eval=52189"><img src="https://paperswithcode.co/api/v1/papers/2612.04415/leaderboard-badge.svg?eval=52189&live=1" alt="Papers with Code: #2 on RoboLab-120"></a>
</p>

<p align="center">
  <a href="https://yujunwei04.github.io/">Junwei&nbsp;Yu</a><sup>1*</sup>, <a href="https://patrickthwu.com/">Tsung-Han&nbsp;Wu</a><sup>1*</sup>, <a href="https://zwcolin.github.io/">Zirui&nbsp;Wang</a><sup>1</sup>, Fangzhou&nbsp;Zhao<sup>1</sup>, Guanyou&nbsp;Li<sup>1</sup>, <br> <a href="https://people.eecs.berkeley.edu/~jegonzal/">Joseph&nbsp;E.&nbsp;Gonzalez</a><sup>1</sup>, 
  <a href="https://www.adamyala.org/">Adam&nbsp;Yala</a><sup>1,2</sup>, <a href="https://dchan.cc/">David&nbsp;M.&nbsp;Chan</a><sup>1†</sup>, <a href="https://xudongfrankwang.github.io/">XuDong&nbsp;Wang</a><sup>1,3†‡</sup>, <a href="https://people.eecs.berkeley.edu/~trevor/">Trevor&nbsp;Darrell</a><sup>1†</sup><br>
  <sup>1</sup>UC&nbsp;Berkeley &nbsp; <sup>2</sup>UCSF &nbsp; <sup>3</sup>Duke&nbsp;University<br>
  <sub>*Equal contribution &nbsp; †Equal advising &nbsp; ‡Project lead</sub>
</p>

<p align="center"> InSync enables the System 2 planner to understand System 1's execution.<br></p>

https://github.com/user-attachments/assets/0d568f27-8476-4458-99eb-315bc94dc716

## 💡 The idea

The System 2 planner (a VLM) often loses track of what the System 1 low-level policy actually did: it asks for the apple while the gripper still holds the lettuce, or reports holding the orange after a failed grasp. An outcome reward cannot tell which command was wrong.

InSync trains the planner with reinforcement learning and adds a rule-based **world-state verifier**: every command is checked against the world state before and after execution, and verified inconsistencies are penalised in the reward. The verifier is used only during training.

<p align="center"><img src="assets/method.png" width="100%" alt="(a) Salad preparation: the System 2 planner falls out of sync with System 1 execution. It asks to pick up the apple while the gripper holds the lettuce, and says it holds the orange after a failed grasp; both errors can be verified. (b) GRPO rewards the episode outcome only; InSync adds a world-state verifier that checks every command and marks the turns it flags"></p>

## 📊 Results

**SR**: task success (%). **Inc.**: planning inconsistency: verified inconsistencies per 100 executed actions (EB-ALFRED), or the share (%) of planner decisions that the verifier flags (RoboLab-120, LIBERO-PRO).

### Symbolic skills: EB-ALFRED, and zero-shot to EB-Habitat

| Planner | Method | EB&#8209;ALFRED SR&nbsp;↑ | EB&#8209;ALFRED Inc.&nbsp;↓ | EB&#8209;Habitat SR&nbsp;↑ (zero&#8209;shot) |
|---|---|:---:|:---:|:---:|
| Qwen3.5&#8209;4B | SFT | 63.3 | 12.57 | 32.3 |
| | GRPO | 72.7 | 7.65 | 43.3 |
| | GiGPO | 79.7 | 4.92 | 41.7 |
| | **InSync** | **83.7** | **2.18** | **56.3** |
| Gemma&#8209;4&#8209;E4B&#8209;it | SFT | 55.7 | 16.86 | 38.3 |
| | GRPO | 74.3 | 14.24 | 39.3 |
| | GiGPO | 69.7 | 12.19 | 39.7 |
| | **InSync** | **80.7** | **2.83** | **53.7** |

300 episodes each. On EB-Habitat, without further training, InSync has at least 1.3× the success of GRPO and GiGPO.

<details>
<summary>Reference models on EB-ALFRED: GPT-6-Astra, GPT-5.6 and prior work</summary>

| Model | SR | Inc. |
|---|:---:|:---:|
| GPT-6-Astra (proprietary) | 89.0 | 0.16 |
| GPT-5.6 (proprietary) | 78.3 | 0.54 |
| RoboAgent-3B (prior work) | 67.0 | – |
| WAP-7B (prior work) | 62.7 | – |
| RoboGPT-R1-3B (prior work, Qwen2.5-VL) | 55.3 | – |

</details>

**It also learns faster.** On EB-ALFRED with Qwen3.5-4B, InSync matches GRPO's best success rate with 3.3× fewer RL steps and 3.9× fewer FLOPs (3.8× and 4.5× for inconsistency).

### A VLA as System 1: RoboLab-120 with frozen π<sub>0.5</sub>

| System | SR&nbsp;↑ | Inc.&nbsp;↓ |
|---|:---:|:---:|
| π<sub>0.5</sub> alone | 17.8 | – |
| VoLo | 29.5 | – |
| Qwen3.5-4B zero-shot + π<sub>0.5</sub> | 13.9 | 7.9 |
| GRPO + π<sub>0.5</sub> | 25.6 | 10.8 |
| GiGPO + π<sub>0.5</sub> | 26.9 | – |
| **InSync + π<sub>0.5</sub>** | **30.3** | **2.9** |

Vague instructions, 120 tasks × 3 trials; the planner in the last four rows is Qwen3.5-4B.

### A WAM as System 1: RoboLab-120 with frozen Cosmos3-Nano-Policy

| System | SR&nbsp;↑ | Inc.&nbsp;↓ |
|---|:---:|:---:|
| DreamZero | 14.9 | – |
| Cosmos3-Nano-Policy alone | 20.6 | – |
| + native Cosmos3 reasoner | 28.6 | – |
| Atomic-WAM | 31.6 | – |
| Qwen3.5-4B zero-shot + Cosmos3 | 18.6 | 14.7 |
| GRPO + Cosmos3 | 34.2 | 6.2 |
| **InSync + Cosmos3** | **40.8** | **3.4** |

The GRPO and InSync planners are trained with Cosmos3-Nano-Policy as System 1.

### Swap the low-level policy without retraining: π<sub>0.5</sub> → Cosmos3-Nano-Policy

<p align="center"><img src="assets/cross_policy.png" width="720" alt="RoboLab-120 with Cosmos3-Nano-Policy as System 1. Success: Cosmos3 alone 20.6, native reasoner 28.6, zero-shot planner (Base) 18.6; planners trained with pi0.5, used zero-shot: GRPO 30.8, GiGPO 30.6, InSync 35.8. Inconsistency: Base 14.7, GRPO 12.2, GiGPO 7.2, InSync 4.3"></p>

### Zero-shot to another benchmark: LIBERO-PRO

With the RoboLab planners, success stays close to π<sub>0.5</sub> alone (27.9 vs 25.4 SR) while inconsistency falls from 18.6 (zero-shot planner) to 5.9 with InSync ([all rows](libero/README.md#results)).

## 📦 Models and data

The InSync planners and the EB-ALFRED training data are on Hugging Face, under [insync-robotics](https://huggingface.co/insync-robotics):

- [`ebalfred-qwen35-insync`](https://huggingface.co/insync-robotics/ebalfred-qwen35-insync): Qwen3.5-4B, EB-ALFRED (symbolic skills)
- [`ebalfred-gemma4-e4b-insync`](https://huggingface.co/insync-robotics/ebalfred-gemma4-e4b-insync): Gemma-4-E4B-it, EB-ALFRED (symbolic skills)
- [`robolab-qwen35-insync-planner-pi05`](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-pi05): Qwen3.5-4B, RoboLab-120, trained with π<sub>0.5</sub>
- [`robolab-qwen35-insync-planner-cosmos3`](https://huggingface.co/insync-robotics/robolab-qwen35-insync-planner-cosmos3): Qwen3.5-4B, RoboLab-120, trained with Cosmos3-Nano-Policy
- [`ebalfred-insync-data`](https://huggingface.co/datasets/insync-robotics/ebalfred-insync-data): the EB-ALFRED training data, 19,819 SFT traces with frames and 3,618 RL start states

## 🧭 Pointers

| Folder | What is there |
|---|---|
| [`embodiedbench/`](embodiedbench/README.md) | **EB-ALFRED**: SFT, RL (InSync, GRPO), evaluation. **EB-Habitat**: zero-shot evaluation. |
| [`robolab/`](robolab/README.md) | **RoboLab-120**: RL over a frozen π<sub>0.5</sub> or Cosmos3-Nano-Policy, evaluation, cross-policy evaluation. |
| [`libero/`](libero/README.md) | **LIBERO-PRO**: zero-shot evaluation of the RoboLab planners. |
| `common/` | Planner prompt, parser and judge shared by `robolab/` and `libero/`; no README. |


**Questions:** please open a [GitHub issue](https://github.com/InSync-robotics/InSync/issues).

## 📝 Citation

```bibtex
@article{yu2026insync,
  title        = {InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning},
  author       = {Yu, Junwei and Wu, Tsung-Han and Wang, Zirui and Zhao, Fangzhou and
                  Li, Guanyou and Gonzalez, Joseph E. and Yala, Adam and Chan, David M. and
                  Wang, XuDong and Darrell, Trevor},
  journal      = {arXiv preprint arXiv:2612.04415},
  year         = {2026}
}
```

## 📜 License

Code: [Apache-2.0](LICENSE). Third-party material and the released weights and data keep their own terms ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## 🙏 Acknowledgements

InSync builds on [verl](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm), [EmbodiedBench](https://github.com/EmbodiedBench/EmbodiedBench), [RoboLab](https://github.com/NVlabs/RoboLab), [VoLoAgent](https://github.com/NVlabs/VoLoAgent), [openpi](https://github.com/Physical-Intelligence/openpi) (π<sub>0.5</sub>), [Cosmos3](https://github.com/NVIDIA/cosmos-framework) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). We thank their authors.

We thank Dengyuhan Dai for helping with figure design.
We thank Zhiyang Jiang for the support throughout this project.
We thank Yutian Chen, Junyi Zhang, Letian Fu, Berke Gökmen, Fiona Ryan, Heekyung (Anne) Lee, and Kumar Krishna Agrawal for their helpful discussions and feedback.

---

<p align="center">⭐ <b>If InSync helps your work, a star would be greatly appreciated!</b> ⭐</p>
