# Third-Party Notices

This repository incorporates or interacts with the following third-party projects and services:

## 1. one-more-rep (Exercise Catalog Metadata)
- **Source**: https://github.com/dreamchaseryuan/one-more-rep
- **License**: MIT License
- **Usage**: `catalog_data.json` is derived solely from the text metadata, canonical exercise IDs, equipment/body-part taxonomy, and workout split structure of `one-more-rep`. No third-party exercise GIFs, videos, or copyrighted images are bundled in this repository.

## 2. Sipeed MaixPy / MaixCAM2 Runtime & Preinstalled NPU Models
- **Source**: https://github.com/sipeed/MaixPy (Apache-2.0) and Sipeed ModelZoo
- **Usage**: On MaixCAM2 hardware, `CoNest Fit` lazily imports `maix` at runtime and loads on-device `.mud`/`.axmodel` weights (`yolo11s_pose.mud` / `yolo11n_pose.mud`, `yolo11s_face.mud` / `yolov8n_face.mud`, `insghtface_webface_r50.mud`) provided by the MaixCAM2 OS image or ModelZoo. Model weights are **not** redistributed in this repository.

## 3. OpenBMB / OpenAI-Compatible Vision Models
- **Source**: https://api.modelbest.cn (`MiniCPM-V-4.7-35B-A3B`, `MiniCPM-V-4.7-1B`) or any user-configured OpenAI-compatible vision chat-completions endpoint.
- **Usage**: Called at runtime using the user's own API key via `VLM_API_KEY` / `MAP_API_KEY` or a local `0600` key file. No credentials are included in this repository.
