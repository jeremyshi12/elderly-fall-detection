# Related Work: Commercial Fall Detection

Fall detection is already sold commercially. This page sorts those products into categories and says where this project sits among them.

**We describe categories only.** We do not repeat prices, accuracy figures or outcome statistics from company websites or press coverage, because we have not verified them and they were not measured on a common benchmark. Company descriptions below come from each company's own site, checked on 2026-12-08.

## The Landscape

| Category | How it senses | Examples | Typical setting |
| --- | --- | --- | --- |
| **Wearables and alert buttons** | Accelerometer in a watch or pendant, or a button the person presses | Smartwatches with built-in fall detection; personal emergency response pendants | Living at home |
| **AI video in care facilities** | Cameras in residents' rooms; AI flags on-the-ground events and staff review a short event clip | [SafelyYou](https://www.safely-you.com/) | Senior living and memory care |
| **Smart light fixtures** | A ceiling light with a built-in sensor and AI that detects falls and alerts care staff on their phones | [Nobi](https://www.nobi.life/) | Care homes and senior living |
| **Consumer AI cameras** | Home cameras whose AI analyses posture and motion on the device and sends alerts to caregivers or family | [Kami](https://kami-ai.com/) (Kami AI, formerly Kami Vision) | Living at home |
| **Radar (camera-free) sensors** | Imaging radar instead of a camera or a wearable | [Vayyar Care](https://vayyar.com/care/) | Elderly care facilities |

**Common threads:**
- **Vision products pair automatic detection with a human step.** Staff, a monitoring centre or family review or confirm an event before acting.
- **Privacy is a selling point in every category.** The products differ in how they address it:
  - no live view, or keeping only event video;
  - avoiding cameras entirely (radar);
  - using only motion data (wearables).
- **Pose-based reasoning is not new.** At least one consumer camera already analyses posture on the device. This project's skeleton-first design is a choice it shares, not an invention.
- **Wearables only work when worn.** Ambient sensors avoid this, at the cost of installing hardware in each room.

## Where This Project Sits

This project is a **course prototype, not a product.** We make no claim that it matches or beats any system above, and we never compared against one. Its numbers come from falls acted by young volunteers in two public datasets ([`README.md`](../README.md#evaluation)). The commercial systems also include what a prototype lacks:
- installation and support;
- human review and response services;
- in some cases, deployment in real care settings.

What the project offers instead is a different set of properties:

- **Open and reproducible.**
  - All code, fixed random seeds, every result as JSON in `results/`, and the exact commands in [`SETUP.md`](../SETUP.md).
  - The trained models are in the repo.
  - A fresh clone can rerun the self-test and every experiment.
- **Commodity webcam.** It runs on an ordinary laptop webcam, a video file or a folder of frames. It needs no special sensor and no cloud service.
- **Skeleton-first.** The fall decision is made from MediaPipe body landmarks, not images. The only image-level step is a zero-shot CLIP check, run once per alert, which can be switched off ([`app.md`](app.md)).
- **Published failure analysis.** The repo documents what goes wrong, not only the headline numbers:
  - which windows the classifier misses and why ([`error_analysis.md`](error_analysis.md));
  - a hypothesis that failed: pose missingness is not a fall signal ([`ablation.md`](ablation.md));
  - a CLIP rule that lost 11 real falls and was replaced ([`alert_logic.md`](alert_logic.md));
  - how poorly the models transfer between datasets ([`upfall_loso.md`](upfall_loso.md)).

Its limits are the ones listed in the [README](../README.md#limitations). The most important is that it has never been tested on elderly people.
