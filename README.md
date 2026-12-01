# AI 智慧病床監測系統（AI-Based Bed Monitoring System）

## 一、專案背景（Background）

隨著高齡化社會的發展，醫療院所及長期照護機構對於病患安全監測的需求逐漸增加。住院病患可能因身體虛弱、行動能力受限或意識狀態不佳，在自行離床或移動的過程中發生跌倒、墜床等意外。然而，傳統照護方式主要仰賴護理人員定時巡視及人工觀察，難以持續掌握每位病患的即時活動狀態。

因此，本專案希望結合人工智慧、電腦視覺與深度學習技術，透過攝影機取得病房影像，利用物件偵測、影像分割及人體姿態估計技術，自動辨識病床位置與病患的身體姿態，並分析人體與病床之間的相對空間關係。未來進一步結合時間序列分析模型，辨識病患的活動行為及潛在危險動作，作為臨床照護與即時警示的輔助工具。

## 二、專案目的（Objectives）

- 利用非接觸式影像監測技術，取得病患的活動資訊
- 利用深度學習模型自動辨識病床的位置與範圍
- 透過人體姿態估計取得人體骨架及關節座標
- 建立人體與病床之間的相對空間關係
- 整合多視角攝影機資訊，降低單一視角及遮擋造成的辨識限制
- 建立輕量化的影像分析系統，使其能於一般筆記型電腦執行
- 建立可供後續行為辨識及異常警示使用的特徵擷取流程

## 三、系統架構（System Architecture）

本專案主要由影像輸入、病床辨識、人體姿態估計、特徵擷取及結果視覺化等模組組成。

### 1. Image Input（影像輸入）

透過單張影像、預錄影片或即時攝影機取得病房影像，作為後續模型分析的輸入，並保留未來擴充多視角攝影機的彈性。

### 2. Bed Detection and Segmentation（病床偵測與分割）

利用 YOLO 預訓練模型偵測影像中的病床位置，取得病床的 Bounding Box 或 Segmentation Mask。本專案亦具備自行訓練的 U-Net 病床分割模型，可作為另一種病床區域辨識方法。

### 3. Human Pose Estimation（人體姿態估計）

使用 MediaPipe Pose 進行人體姿態估計，取得人體各關節的座標及骨架資訊，將原始影像轉換為可供後續分析的結構化人體特徵。

### 4. Feature Extraction and Fusion（特徵擷取與融合）

整合病床位置與人體骨架資訊，規劃擷取以下特徵：

- 人體關節座標
- 人體關節角度
- 人體軀幹傾斜角度
- 人體與病床的相對位置
- 人體關節與病床邊界的距離
- 人體骨架與病床區域的重疊程度
- 人體關節隨時間的位移變化

### 5. Visualization（結果視覺化）

透過圖形化使用者介面（Graphical User Interface, GUI），將病床辨識結果與人體骨架疊加至原始影像，以呈現模型的推論結果。

## 四、使用技術（Technologies）

- Python：主要程式開發語言
- OpenCV：影像讀取、前處理及即時影像擷取
- YOLO：病床物件偵測與實例分割
- U-Net：病床影像語意分割
- MediaPipe：人體姿態估計與骨架擷取
- TensorFlow / Keras：U-Net 模型載入與推論
- PyTorch：YOLO 模型推論
- NumPy：座標運算及特徵處理
- Tkinter：圖形化使用者介面

## 五、未來發展（Future Work）

目前專案主要著重於病床辨識、人體姿態估計及影像分析流程的建立。未來將進一步導入時間序列分析與行為辨識技術，以提升系統在智慧醫療照護場域中的應用價值。

- 多視角攝影機資訊融合（Multi-Camera Fusion）
- 人體與病床相對位置的定量分析
- 時間卷積網路（Temporal Convolutional Network, TCN）
- 空間時間圖卷積網路（Spatial-Temporal Graph Convolutional Network, ST-GCN）
- 躺臥、翻身、坐起及離床等行為辨識
- 跌倒與墜床等異常行為偵測
- 即時警報與護理站通知系統
- 模型輕量化與即時推論效能最佳化
- 臨床場域測試與系統效能驗證

## 六、專案資訊（Project Information）

### 專案功能

- **圖片分析**：選取圖片，在 GUI 查看病床遮罩、人體骨架與離床風險
- **影片分析**：逐幀處理預錄影片，可使用 GUI 預覽，或使用命令列輸出標註影片
- **即時攝影機**：即時顯示病床區域、人體骨架和風險等級
- **風險分級**：依人體關節與病床區域的相對位置分為 `LOW`、`MEDIUM`、`HIGH`。資訊不足時，依執行模式顯示 `UNKNOWN` 或 `N/A`

### 分析流程

1. **YOLO** 偵測病床與人體，提供病床框和人體位置
2. **U-Net** 產生病床遮罩，並以 YOLO 的病床框限制遮罩範圍
3. **MediaPipe Pose** 擷取人體關節，將骨架疊加到畫面上
4. **規則式風險評估** 根據關節與床區的重疊、肢體是否越過床緣、估計的身體中心位置與軀幹角度計算風險

### 安裝

在專案根目錄執行。使用 GUI 的 Python 環境需提供 Tkinter

```powershell
python -m pip install -r requirements.txt
```

將以下模型檔放在 `config.py` 所在的資料夾。模型權重需另外取得

| 模型檔案 | 用途 |
| --- | --- |
| `病床分割模型.keras 的副本` | U-Net 病床分割。若檔名不同，請更新 `config.py` 的 `MODEL_PATH`。 |
| `yolo26n-seg.pt` | YOLO 病床與人體偵測。 |
| `pose_landmarker_lite.task` | 使用 MediaPipe Tasks API 時的姿態模型。 |

### 執行

#### 圖形介面

```powershell
python predict_image_gui.py
python predict_video_gui.py
python predict_webcam_gui.py
```

圖片版開啟後，按 **Select Image** 選取圖片，再按 **Analyze**。勾選 **Show YOLO person box** 可顯示人體偵測框
