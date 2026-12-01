# AI 智慧病床監測系統（AI-Based Bed Monitoring System）

## 一、專案背景（Background）

隨著高齡化社會的發展，醫療院所及長期照護機構對於病患安全監測的需求逐漸增加。住院病患可能因身體虛弱、行動能力受限或意識狀態不佳，在自行離床或移動的過程中發生跌倒、墜床等意外。然而，傳統照護方式主要仰賴護理人員定時巡視及人工觀察，難以持續掌握每位病患的即時活動狀態。

因此，本專案希望結合人工智慧、電腦視覺與深度學習技術，透過攝影機取得病房影像，利用物件偵測、影像分割及人體姿態估計技術，自動辨識病床位置與病患的身體姿態，並分析人體與病床之間的相對空間關係。未來進一步結合時間序列分析模型，辨識病患的活動行為及潛在危險動作，作為臨床照護與即時警示的輔助工具。

## 二、專案目的（Objectives）

- 支援以單張圖片、預錄影片或即時攝影機進行非接觸式影像分析。
- 自動定位病床並產生病床遮罩。
- 擷取人體骨架與關節座標，分析人體與病床的相對位置。
- 依影像中的可見特徵計算離床風險分數與等級。
- 提供圖形介面和命令列工具，方便預覽分析結果或輸出標註影像。

## 三、系統架構（System Architecture）

### 1. 影像輸入（Image Input）

使用 OpenCV 讀取圖片、預錄影片或即時攝影機畫面。影片與攝影機以畫格為單位處理，部分偵測結果會在兩次更新之間沿用。

### 2. 病床偵測與分割（Bed Detection and Segmentation）

圖片 GUI、影片和攝影機模式使用 YOLO 偵測病床與人體。YOLO 的病床框用於限制 U-Net 病床遮罩的範圍，並檢查床區是否足以進行風險分析。

### 3. 人體姿態估計（Human Pose Estimation）

使用 MediaPipe Pose 擷取人體骨架。有有效床區時，程式優先選取與床區最相關的人體偵測結果，再將裁切區域中的關節座標換回原始畫面，供疊圖與風險評估使用。

### 4. 特徵擷取與風險評估（Feature Extraction and Risk Assessment）

系統依目前畫面中可取得的關節和床區資訊，以規則計分。評估項目包括：

- 可見關節落在病床遮罩內的比例。
- 髖部中心、膝蓋或腳踝是否超出床區。
- 人體骨架的肢段是否延伸到床區外。
- 估計的身體中心是否位於床區內，以及是否接近床緣。
- 肩部相對於髖部的高度，以及軀幹方向與病床方向的夾角。

輸出等級為 `LOW`、`MEDIUM` 或 `HIGH`。姿態或床區資訊不足時，畫面可能顯示 `UNKNOWN` 或 `N/A`。

### 5. 結果視覺化（Visualization）

畫面可疊加病床遮罩、人體骨架與風險等級。圖片 GUI 另可勾選 **Show YOLO person box**，顯示 YOLO 選取的人體偵測框。

## 四、使用技術（Technologies）

| 技術 | 用途 |
| --- | --- |
| Python | 程式開發與推論流程整合 |
| OpenCV | 圖片與影片讀取、攝影機擷取、影像處理與標註 |
| Ultralytics YOLO | 病床與人體偵測 |
| U-Net、TensorFlow / Keras | 病床遮罩分割 |
| MediaPipe Pose | 人體關節座標與骨架擷取 |
| NumPy | 遮罩、關節座標與幾何特徵運算 |
| Tkinter、Pillow | 圖形介面與影像預覽 |
| Matplotlib | 命令列圖片分析的比較圖輸出 |

## 五、模型來源（Model Sources）

### 1. YOLO — 病床物件偵測

本專案採用 Ultralytics 所開發的輕量化 YOLO 模型，利用 COCO Dataset 預訓練權重辨識影像中的病床（Bed），取得病床的空間位置及區域範圍，作為後續人體與病床相對位置分析的依據。

- 開發團隊：Ultralytics
- 建議模型：YOLOv8n / YOLOv8n-seg
- 預訓練資料集：COCO Dataset
- 官方 GitHub：https://github.com/ultralytics/ultralytics
- Hugging Face：https://huggingface.co/Ultralytics/YOLOv8
- 官方文件：https://docs.ultralytics.com/
- COCO Dataset：https://cocodataset.org/

### 2. U-Net — 病床影像分割

本專案另採用工作坊中自行訓練的 U-Net 病床分割模型，透過語意分割（Semantic Segmentation）取得病床的像素級區域資訊，作為病床定位及人體與病床重疊程度分析的依據。

- 模型架構：U-Net
- 輸入影像尺寸：128 × 128（依模型資料夾命名推定）
- 開發框架：TensorFlow / Keras
- 模型權重：`病床分割模型.keras`
- 模型來源：114-2 AI 智慧醫療三日工作坊，第 03 組
- 原始論文：[U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)

### 3. MediaPipe Pose — 人體姿態估計

本專案採用 Google 所開發的 MediaPipe Pose 人體姿態估計技術，取得人體 33 個骨架關鍵點（Pose Landmarks），並透過關節座標計算人體關節角度、軀幹傾斜角度、人體移動速度及人體與病床之間的相對空間關係，作為後續行為判斷的依據。

- 開發團隊：Google
- 模型架構：BlazePose
- 人體骨架關鍵點數量：33
- 官方 GitHub：https://github.com/google-ai-edge/mediapipe
- 官方文件：https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- 原始論文：[BlazePose: On-device Real-time Body Pose Tracking](https://arxiv.org/abs/2006.10204)

## 六、安裝與執行（Setup and Usage）

### 安裝套件

在專案根目錄執行以下指令。GUI 需使用支援 Tkinter 的 Python 環境。

```powershell
python -m pip install -r requirements.txt
```

### 放置模型

將模型放在 `config.py` 所在的資料夾。模型權重需另外取得。

| 模型檔案 | 用途 |
| --- | --- |
| `病床分割模型.keras 的副本` | U-Net 病床分割模型。若檔名不同，請更新 `config.py` 中的 `MODEL_PATH`。 |
| `yolo26n-seg.pt` | YOLO 病床與人體偵測模型。 |
| `pose_landmarker_lite.task` | 使用 MediaPipe Tasks API 時所需的姿態模型。 |

### 圖形介面

```powershell
python predict_image_gui.py
python predict_video_gui.py
python predict_webcam_gui.py
```

## 參考文獻（References）

1. Ultralytics. YOLOv8. https://github.com/ultralytics/ultralytics
2. Lin, T. Y., et al. (2014). Microsoft COCO: Common Objects in Context. https://arxiv.org/abs/1405.0312
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597
4. Bazarevsky, V., et al. (2020). BlazePose: On-device Real-time Body Pose Tracking. https://arxiv.org/abs/2006.10204

圖片版開啟後，按 **Select Image** 選取圖片，再按 **Analyze**。勾選 **Show YOLO person box** 可顯示人體偵測框
