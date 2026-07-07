
计算机视觉深度学习基于YOLOV11的无人机火灾烟雾早期预警系统 YOLOV8模型如何训练无人机火灾烟雾检测数据集（含部分普通视角）
@[toc]
## 本期数据集描述：

无人机火灾烟雾检测数据集，
YOLO格式
[1]训练集14122张
[2]测试集4306张
[3]验证集3099张
2个类别，烟雾，火（火焰）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0f6f6f668b084cf499ee269345d291d1.png)


1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6c01fa8335c14f1cb3a45034ece76220.png)










1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/825698be58e44f0daeec3b382b908f93.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f9941679e7b248858a02a60282db3347.png)







![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d05cc2c40f2f47d184a7ce484a462549.png)


---

## ✅ 一、D-fire 数据集信息表

| **项目** | **详情** |
|--------|--------|
| **数据集名称** | D-fire（Drone-based Fire and Smoke Detection Dataset） |
| **采集方式** | 无人机 + 普通摄像头（含高空俯视与地面视角） |
| **图像总数** | 21,527 张 |
| - 训练集 | 14,122 张 |
| - 验证集 | 3,099 张 |
| - 测试集 | 4,306 张 |
| **标注格式** | YOLO 格式（.txt 文件，边界框归一化坐标） |
| **类别数量** | 2 类 |
| **类别列表** | - `smoke`：烟雾<br> - `fire`：火焰 |
| **图像分辨率** | 多样，常见为 1920×1080 或 1280×720 |
| **应用场景** | 森林火灾监测、城市消防预警、无人机巡检、智能安防 |
| **性能指标参考** | mAP@0.5 ≈ 92%（见 Recall-Confidence 曲线） |

---

### 📊 类别分布统计（示例）

| 类别 | 图像数（估算） | 边界框数（估算） | 特点 |
|------|----------------|------------------|------|
| `smoke` | ~10,000 | ~35,000 | 扩散性强、边缘模糊、易受光照影响 |
| `fire` | ~7,000 | ~20,000 | 明亮区域、颜色集中（红/橙）、动态变化快 |

> ⚠️ 注：具体框数未提供，但根据数据量可推断总框数在 5万~7万之间。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7e152b94d88a49d78d69bdabb1eb8c53.png)

### 📈 Recall-Confidence Curve 分析（附图说明）

![外链图片转存失败,源站可能有防盗链机制,建议将图片保存下来直接上传](https://img-home.csdnimg.cn/images/20230724024159.png?origin_url=https%3A%2F%2Fvia.placeholder.com%2F600x400%3Ftext%3DRecall-Confidence%2BCurve&pos_id=img-HimxkyUv-1761698963961)

- **蓝色曲线（all classes）**：整体召回率在置信度 0.000 时达到 **92%**，表明模型对低置信度预测仍保持高召回。
- **浅蓝曲线（smoke）**：烟雾检测召回率更高，尤其在低置信度下表现优异（适合早期预警）。
- **橙色曲线（fire）**：火焰检测在中高置信度下稳定，但低置信度召回略低（可能因火焰小或被遮挡）。

✅ **结论**： **早期火灾识别能力**，特别适合用于 **无人机主动巡检系统**。

---

## ✅ 二、YOLOv8 训练代码（完整）

### 1. 环境安装

```bash
pip install ultralytics opencv-python numpy matplotlib
```

---

### 2. 数据目录结构建议

```
d_fire_dataset/
├── images/
│   ├── train/
│   │   ├── img_00001.jpg
│   │   └── ...
│   ├── val/
│   │   ├── img_00500.jpg
│   │   └── ...
│   └── test/
│       ├── img_01000.jpg
│       └── ...
├── labels/
│   ├── train/
│   │   ├── img_00001.txt
│   │   └── ...
│   ├── val/
│   │   ├── img_00500.txt
│   │   └── ...
│   └── test/
│       ├── img_01000.txt
│       └── ...
├── data.yaml
└── classes.txt
```

---

### 3. `data.yaml` 配置文件

```yaml
# d_fire_dataset/data.yaml
train: ./d_fire_dataset/images/train
val: ./d_fire_dataset/images/val
test: ./d_fire_dataset/images/test

nc: 2
names: ['smoke', 'fire']
```

---

### 4. 训练脚本：`train.py`

```python
from ultralytics import YOLO
import torch

# 检查设备
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 加载预训练模型（推荐使用 yolov8m 或 yolov8l）
model = YOLO("yolov8m.pt")  # 可选: yolov8s, yolov8m, yolov8l, yolov8x

# 开始训练
results = model.train(
    data='d_fire_dataset/data.yaml',
    epochs=150,
    imgsz=640,                  # 输入尺寸
    batch=32,                   # 批次大小（显存允许情况下越大越好）
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.1,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    patience=20,
    project="runs/d_fire",
    name="exp_yolov8m",
    save=True,
    save_period=10,
    device=device,
    workers=8,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    shear=2.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,             # 对烟雾扩散增强有效
    close_mosaic=15,            # 最后15轮关闭 Mosaic
)
```

---

### 5. 模型验证

```python
# 验证模型性能
metrics = model.val()
print(f"mAP@0.5: {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")
```

---

## ✅ 三、推理代码（带可视化与计数）

```python
# predict.py
from ultralytics import YOLO
import cv2

# 加载最佳模型
model = YOLO("runs/d_fire/exp_yolov8m/weights/best.pt")

# 推理单张图像
img_path = "test_fire_scene.jpg"
results = model.predict(
    source=img_path,
    imgsz=640,
    conf=0.25,               # 降低阈值以捕捉弱烟雾
    iou=0.45,
    save=True,
    project="inference",
    name="fire_smoke_results",
    show_labels=True,
    show_conf=True
)

# 统计检测结果
for r in results:
    smoke_count = len([b for b in r.boxes.cls.cpu().numpy() if b == 0])
    fire_count = len([b for b in r.boxes.cls.cpu().numpy() if b == 1])
    print(f"检测到：{smoke_count} 个烟雾，{fire_count} 个火焰")
```

---

## ✅ 四、高级技巧（提升火灾检测性能）

### 1. **滑动窗口推理**（处理大图）

```python
def sliding_window_predict(image_path, model, window_size=640, stride=400):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    results = []

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            window = img[y:y+window_size, x:x+window_size]
            result = model(window, imgsz=window_size, conf=0.2)
            for det in result[0].boxes:
                box = det.xyxy[0].cpu().numpy()
                box[::2] += x
                box[1::2] += y
                results.append(box)
    return results
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dd9c0cf4b21b40cb8b24f1344c4ed1ec.png)

### 2. **导出模型用于部署**

```python
# 导出 ONNX
model.export(format="onnx", dynamic=True, opset=12, imgsz=640)

# 导出 TensorRT（高性能推理）
model.export(format="engine", half=True, dynamic=True, imgsz=640)
```

---

## ✅ 五、总结

| 项目 | 建议 |
|------|------|
| **模型选择** | `yolov8m` 或 `yolov8l` 平衡精度与速度 |
| **输入尺寸** | 640×640（足够捕捉细节） |
| **关键增强** | `copy_paste`, `mosaic` 提升小目标召回 |
| **置信度阈值** | 设置 `conf=0.25` 以提高烟雾检测灵敏度 |
| **应用方向** | 无人机自动巡航、森林防火监控、智慧城市安防 |

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fe90a8b6d8df467cb7ed2ba016dba6f9.png)

