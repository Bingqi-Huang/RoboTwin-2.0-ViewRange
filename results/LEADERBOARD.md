# RoboTwin 2.0-ViewRange Reference Leaderboard

All numbers below are computed directly from the streamlined per-episode JSONL records using `scripts/score_results.py` (`10,000` task-cluster bootstrap resamples, `seed = 0`).

> **Submission Tracks:** **Track A (*ViewRange SFT*)** covers checkpoints fine-tuned strictly on the official RoboTwin 2.0-ViewRange multi-view training set (`2,500` demonstrations, `50` tasks). **Track B (*Off-the-Shelf / Unrestricted*)** covers public pretrained/post-trained checkpoints evaluated zero-shot without ViewRange training, as well as policies trained with external datasets.

---

## 1. Full Tier (50 tasks × 50 episodes × 6 groups = 15,000 episodes / model)

Evaluates four public RoboTwin WAM checkpoints both **zero-shot (as released)** and **after standard multi-view supervised fine-tuning (+ ViewRange SFT)** on the `2,500`-demonstration ViewRange training set.

| Rank | Model | Base Weights | Training | Track | Normal | Training Range | Held Out | Near | Middle | Far | New (mean) | Official RoboTwin 2.0-Plus |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | LingBot-VA (RoboTwin) + ViewRange SFT | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | ViewRange SFT | Track A | 80.4 | 77.0 | 75.9 | 56.4 | 37.1 | 26.1 | **39.9** | 60.8 |
| 2 | OpenWAM-Alpha-Sim-RoboTwin-Full + ViewRange SFT | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | ViewRange SFT | Track A | 90.6 | 88.2 | 76.3 | 52.2 | 24.6 | 16.5 | **31.1** | 57.4 |
| 3 | OpenWAM-Study Dual-System IDM + ViewRange SFT | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | ViewRange SFT | Track A | 90.1 | 85.5 | 80.2 | 45.1 | 20.7 | 12.0 | **25.9** | 61.0 |
| 4 | OpenWAM-Study Single-System Vanilla + ViewRange SFT | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | ViewRange SFT | Track A | 90.4 | 83.4 | 74.8 | 34.8 | 12.9 | 7.8 | **18.5** | 49.7 |
| 5 | LingBot-VA (RoboTwin) | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | Zero-Shot | Track B | 90.6 | 46.2 | 34.4 | 22.4 | 17.0 | 12.5 | **17.3** | 26.0 |
| 6 | OpenWAM-Alpha-Sim-RoboTwin-Full | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | Zero-Shot | Track B | 92.8 | 45.7 | 32.1 | 20.6 | 14.7 | 9.9 | **15.1** | 26.8 |
| 7 | OpenWAM-Study Dual-System IDM | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | Zero-Shot | Track B | 86.6 | 30.1 | 19.8 | 10.7 | 6.7 | 4.6 | **7.3** | 10.2 |
| 8 | OpenWAM-Study Single-System Vanilla | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | Zero-Shot | Track B | 84.6 | 26.7 | 18.8 | 9.0 | 6.1 | 5.3 | **6.8** | 8.4 |

### 1.1 Paired Effect of Multi-View Fine-Tuning (`ViewRange SFT − Official Checkpoint`, pp, 95% CI)

| Base Model | Normal | Training Range | Held Out | Near | Middle | Far | New (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenWAM-Alpha-Sim-RoboTwin-Full | -2.2 [-4.2, -0.3] | +42.6 [+38.6, +46.4] | +44.2 [+40.1, +48.0] | +31.6 [+27.5, +35.8] | +9.9 [+6.6, +13.4] | +6.6 [+4.1, +9.4] | +16.1 [+13.3, +18.9] |
| OpenWAM-Study Single-System Vanilla | +5.8 [+3.0, +8.9] | +56.7 [+53.0, +60.3] | +56.0 [+51.6, +60.2] | +25.8 [+21.9, +29.9] | +6.8 [+3.9, +10.1] | +2.5 [+0.1, +5.0] | +11.7 [+9.0, +14.6] |
| OpenWAM-Study Dual-System IDM | +3.4 [+0.3, +7.2] | +55.4 [+51.8, +58.7] | +60.4 [+56.6, +64.0] | +34.4 [+30.3, +38.7] | +14.0 [+10.2, +18.0] | +7.4 [+4.4, +10.6] | +18.6 [+15.3, +22.1] |
| LingBot-VA (RoboTwin) | -10.2 [-14.2, -6.5] | +30.7 [+26.2, +35.2] | +41.4 [+36.0, +46.9] | +34.1 [+28.9, +39.3] | +20.2 [+15.4, +25.1] | +13.6 [+10.0, +17.4] | +22.6 [+18.4, +26.9] |

### 1.2 Paired Per-Axis Fine-Tuning Effect (`ViewRange SFT − Official Checkpoint`, pp, 95% CI)

| Base Model | Region | Distance | Azimuth | Elevation | Rotation |
|---|---|---:|---:|---:|---:|
| OpenWAM-Alpha-Sim-RoboTwin-Full | Training Range | +43.5 [+37.2, +50.0] | +58.6 [+52.3, +64.6] | +2.8 [-0.3, +6.0] | +63.8 [+57.7, +70.0] |
| OpenWAM-Alpha-Sim-RoboTwin-Full | New Cameras | +11.0 [+5.3, +16.1] | +26.5 [+21.4, +32.0] | -19.0 [-24.6, -13.3] | +45.2 [+39.8, +50.8] |
| OpenWAM-Study Single-System Vanilla | Training Range | +63.2 [+57.4, +68.6] | +62.3 [+57.1, +67.4] | +28.5 [+22.8, +34.3] | +71.8 [+66.8, +76.7] |
| OpenWAM-Study Single-System Vanilla | New Cameras | +8.6 [+3.2, +12.9] | +16.2 [+11.8, +20.8] | -4.6 [-8.4, -1.1] | +26.6 [+20.9, +32.6] |
| OpenWAM-Study Dual-System IDM | Training Range | +58.9 [+52.9, +64.5] | +64.9 [+59.7, +70.3] | +23.3 [+16.8, +30.2] | +73.3 [+68.0, +78.3] |
| OpenWAM-Study Dual-System IDM | New Cameras | +14.3 [+9.2, +18.9] | +23.1 [+17.9, +28.7] | -0.6 [-5.1, +3.4] | +37.5 [+31.6, +43.7] |
| LingBot-VA (RoboTwin) | Training Range | +31.4 [+24.5, +38.2] | +43.5 [+37.5, +49.5] | -8.2 [-12.3, -4.2] | +55.0 [+48.0, +61.5] |
| LingBot-VA (RoboTwin) | New Cameras | +31.3 [+24.5, +38.3] | +20.9 [+15.7, +26.5] | -3.3 [-6.5, -0.2] | +40.9 [+34.3, +47.3] |

---

## 2. Compact Tier (20 tasks × 5 episodes × 6 groups = 600 episodes / model)

The compact tier is an exact strict subset of the full tier (the first `5` episodes of `20` stratified tasks) supporting rapid evaluation across `24` public WAM checkpoints, OpenWAM architecture/encoder studies, and ViewRange SFT baselines. Because it uses fewer tasks and episodes per task, confidence intervals are wider and axis weights are `40%` distance / `20%` azimuth / `20%` elevation / `20%` rotation.

| Rank | Category | Model | Base Weights | Training | Track | Normal | Training Range | Held Out | Near | Middle | Far | New (mean) |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | ViewRange SFT Baseline | LingBot-VA (RoboTwin) + ViewRange SFT | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | ViewRange SFT | Track A | 71 | 78 | 73 | 57 | 36 | 26 | **39.7** |
| 2 | ViewRange SFT Baseline | OpenWAM-Study Dual-System IDM + ViewRange SFT | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | ViewRange SFT | Track A | 92 | 91 | 85 | 52 | 27 | 20 | **33.0** |
| 3 | ViewRange SFT Baseline | OpenWAM-Alpha-Sim-RoboTwin-Full + ViewRange SFT | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | ViewRange SFT | Track A | 95 | 90 | 78 | 50 | 30 | 17 | **32.3** |
| 4 | External Public WAM | PICA-WAM (InternW0-Delta) | [`xdzouyd/PICA-WAM (internw0_delta/robotwin.pt)`](https://huggingface.co/xdzouyd/PICA-WAM) | Zero-Shot | Track B | 90 | 70 | 71 | 39 | 27 | 22 | **29.3** |
| 5 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System Joint Self-Attn (Video Reads Action) | [`OpenWAM/robotwin_dual_system_joint_self_attention_video_sees_action`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_video_sees_action) | Zero-Shot | Track B | 86 | 51 | 36 | 25 | 22 | 19 | **22.0** |
| 6 | ViewRange SFT Baseline | OpenWAM-Study Single-System Vanilla + ViewRange SFT | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | ViewRange SFT | Track A | 89 | 87 | 68 | 36 | 15 | 12 | **21.0** |
| 7 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System Joint Self-Attn (Isolated) | [`OpenWAM/robotwin_dual_system_joint_self_attention_isolated`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_isolated) | Zero-Shot | Track B | 92 | 56 | 39 | 23 | 22 | 17 | **20.7** |
| 8 | OpenWAM-Study Visual Encoder | OpenWAM-Study DINOv3 (From Scratch) | [`OpenWAM/robotwin_dual_system_joint_self_attention_dinov3`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_dinov3) | Zero-Shot | Track B | 83 | 47 | 35 | 22 | 23 | 17 | **20.7** |
| 9 | External Public WAM | LingBot-VA (RoboTwin) | [`robbyant/lingbot-va-posttrain-robotwin`](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) | Zero-Shot | Track B | 91 | 49 | 36 | 24 | 14 | 12 | **16.7** |
| 10 | OpenWAM-Study Visual Encoder | OpenWAM-Study Wan2.2 VAE (From Scratch) | [`OpenWAM/robotwin_dual_system_joint_self_attention_wan22_vae`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_wan22_vae) | Zero-Shot | Track B | 92 | 40 | 27 | 22 | 13 | 12 | **15.7** |
| 11 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System Joint Self-Attn (Mutual) | [`OpenWAM/robotwin_dual_system_joint_self_attention_mutual`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_mutual) | Zero-Shot | Track B | 94 | 40 | 33 | 19 | 14 | 12 | **15.0** |
| 12 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System Joint Self-Attn | [`OpenWAM/robotwin_dual_system_joint_self_attention`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention) | Zero-Shot | Track B | 92 | 51 | 28 | 24 | 11 | 9 | **14.7** |
| 13 | OpenWAM-Study Architecture | OpenWAM-Study Tri-System Joint Self-Attn | [`OpenWAM/robotwin_tri_system_joint_self_attention`](https://huggingface.co/OpenWAM/robotwin_tri_system_joint_self_attention) | Zero-Shot | Track B | 92 | 48 | 36 | 19 | 12 | 13 | **14.7** |
| 14 | External Public WAM | Faster-WAM | [`hustvl/FasterWAM (robotwin/step_029355.pt)`](https://huggingface.co/hustvl/FasterWAM) | Zero-Shot | Track B | 95 | 48 | 35 | 21 | 12 | 9 | **14.0** |
| 15 | External Public WAM | InternW0 (RoboTwin-clean) | [`InternRobotics/InternW0-RoboTwin-clean`](https://huggingface.co/InternRobotics/InternW0-RoboTwin-clean) | Zero-Shot | Track B | 85 | 46 | 39 | 18 | 14 | 9 | **13.7** |
| 16 | OpenWAM-Alpha | OpenWAM-Alpha-Sim-RoboTwin-Full | [`OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`](https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full) | Zero-Shot | Track B | 96 | 52 | 35 | 21 | 12 | 8 | **13.7** |
| 17 | OpenWAM-Study Visual Encoder | OpenWAM-Study FLUX.2 VAE (From Scratch) | [`OpenWAM/robotwin_dual_system_joint_self_attention_flux2`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_flux2) | Zero-Shot | Track B | 87 | 39 | 26 | 21 | 10 | 10 | **13.7** |
| 18 | External Public WAM | Motus (RoboTwin 2.0) | [`motus-robotics/Motus_robotwin2`](https://huggingface.co/motus-robotics/Motus_robotwin2) | Zero-Shot | Track B | 88 | 39 | 31 | 19 | 9 | 12 | **13.3** |
| 19 | OpenWAM-Study Visual Encoder | OpenWAM-Study V-JEPA 2.1 (From Scratch) | [`OpenWAM/robotwin_dual_system_joint_self_attention_vjepa21`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_self_attention_vjepa21) | Zero-Shot | Track B | 34 | 26 | 21 | 17 | 8 | 7 | **10.7** |
| 20 | External Public WAM | ImageWAM (FLUX.2-4B) | [`yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin`](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin) | Zero-Shot | Track B | 94 | 49 | 30 | 13 | 8 | 10 | **10.3** |
| 21 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System IDM | [`OpenWAM/robotwin_dual_system_idm`](https://huggingface.co/OpenWAM/robotwin_dual_system_idm) | Zero-Shot | Track B | 86 | 36 | 21 | 12 | 8 | 7 | **9.0** |
| 22 | OpenWAM-Study Architecture | OpenWAM-Study Single-System MoE | [`OpenWAM/robotwin_single_system_moe`](https://huggingface.co/OpenWAM/robotwin_single_system_moe) | Zero-Shot | Track B | 88 | 33 | 23 | 10 | 6 | 10 | **8.7** |
| 23 | OpenWAM-Study Architecture | OpenWAM-Study Dual-System Joint Cross-Attn | [`OpenWAM/robotwin_dual_system_joint_cross_attention`](https://huggingface.co/OpenWAM/robotwin_dual_system_joint_cross_attention) | Zero-Shot | Track B | 91 | 34 | 19 | 6 | 10 | 8 | **8.0** |
| 24 | OpenWAM-Study Architecture | OpenWAM-Study Single-System Vanilla | [`OpenWAM/robotwin_single_system_vanilla`](https://huggingface.co/OpenWAM/robotwin_single_system_vanilla) | Zero-Shot | Track B | 83 | 27 | 23 | 5 | 7 | 9 | **7.0** |
