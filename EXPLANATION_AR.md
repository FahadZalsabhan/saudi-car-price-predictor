# شرح مشروع توقع أسعار السيارات المستعملة في السعودية — Saudi CarPrice (Week 4)

هذا الدليل يشرح فكرة المشروع، خطوات الـ **Machine Learning**، مقارنة النماذج، هيكل ملفات الـ **Production** (مطابق لأسلوب مشروع الأسبوع الثالث `snapdetect-app`)، وطريقة التشغيل خطوة بخطوة على أي جهاز.

---

## 1. فكرة المشروع (Project Goal)

في الأسبوع الثالث (`snapdetect-app`) استدعينا نموذجاً جاهزاً من **Hugging Face** لاكتشاف الأجسام في الصور عبر **FastAPI + Gradio**.  
في هذا المشروع (**Week 4**)، استبدلنا النموذج الخارجي بـ **نموذج Machine Learning (Regression) درّبناه وحفظناه محلياً بأنفسنا** باستخدام مكتبة **`scikit-learn`** لتوقع أسعار السيارات المستعملة في السعودية (**SAR**) بناءً على مواصفات السيارة، ثم ربطناه بنفس بنية الـ **Production** النظيفة:

* واجهة API عبر **FastAPI** (`POST /predict`)
* واجهة ويب تفاعلية عبر **Gradio** (`/ui`)
* طبقة خدمة موحّدة (`PredictionService`) للتحقق من المدخلات (**Input Validation**) وتسجيل كل طلب (**JSONL Logging**)

---

## 2. البيانات المستخدمة (Dataset)

* **المصدر:** Kaggle — *Saudi Arabia Used Cars Dataset* (من موقع **سيارة Syarah.com**).
* **الملف:** `UsedCarsSA_Clean_EN.csv` (**8,035 صف × 13 عمود** قبل التنظيف).
* **الهدف (Target):** عمود `Price` (السعر بالريال السعودي `SAR`).
* **الميزات (Features — 11 عموداً بعد حذف `Negotiable`):**
  * **Numerical Features (3):** `Year` (سنة الصنع)، `Engine_Size` (حجم المكينة باللتر)، `Mileage` (الممشى بالكيلومتر).
  * **Categorical Features (8):** `Make` (الشركة)، `Type` (الموديل)، `Origin` (الوارد: `Saudi` / `Gulf Arabic` / `Other` / `Unknown`)، `Color` (اللون)، `Options` (الفئة: `Standard` / `Semi Full` / `Full`)، `Fuel_Type` (الوقود)، `Gear_Type` (القير)، `Region` (المنطقة/المدينة).

---

## 3. رحلة الـ Machine Learning (من `car_price_model.ipynb` و`train.py`)

### أ) الاستكشاف والتنظيف (EDA & Data Cleaning)
أثناء تحليل **EDA (Exploratory Data Analysis)** اكتشفنا مشاكل حقيقية في البيانات وعالجناها كالتالي:

1. **حذف الصفوف المكررة (`drop_duplicates`):** كانت هناك **3** صفوف مكررة.
2. **حذف الأسعار الصفرية والمنخفضة غير المنطقية (`Price >= 5,000`):**
   * السيارات التي تكون "على السوم" (`Negotiable == True`) سعرها مسجّل `0` (**2,527 صفاً**).
   * وبعض الإعلانات مسجّل فيها القسط الشهري أو رقم تجريبي مثل `1` ريال أو `1,364` ريال.
3. **حذف الممشى الشاذ (`Mileage <= 1,000,000`):** كانت هناك **43** سيارة بممشى أخطاء إدخال (وصل أحدها إلى `20,000,000` كم!).
4. **حذف الممشى المشبوه للسيارات القديمة:** حذف أي سيارة `Year <= 2015` وممشاها `Mileage < 1,000` كم.
5. **حذف عمود `Negotiable`:** لأن كل الصفوف المتبقية لها سعر محدد ثابت (`False`).

* **النتيجة:** تبقّى **5,079 سيارة نظيفة** (حُذف **2,956** صفاً).
* **التقسيم (`train_test_split`):** **80% Training** (`4,063` صف) و **20% Testing** (`1,016` صف) مع `random_state=42`.

---

### ب) تجهيز البيانات (Preprocessing) ودمجها داخل `Pipeline`
استخدمنا **`ColumnTransformer`** داخل **`Pipeline`** واحد لضمان تطبيق نفس التحويلات في التدريب وفي وقت التشغيل (**Production**) ومنع **Data Leakage**:

* للأعمدة الرقمية (`Year`, `Engine_Size`, `Mileage`):
  1. **`PolynomialFeatures(degree=2, include_bias=False)`**: لإنشاء الحدود التربيعية والتفاعلات (مثل $Year^2$ و $Year \times Mileage$) لأن انخفاض سعر السيارة ليس خطاً مستقيماً تماماً.
  2. **`StandardScaler()`**: لتوحيد المقاييس (`mean = 0`, `std = 1`).
* للأعمدة النصية (Categorical):
  * **`OneHotEncoder(handle_unknown="ignore")`**: لتحويل الفئات إلى أعمدة ثنائية (0/1) وتجاهل أي فئة جديدة بأمان دون حدوث خطأ في الإنتاج.
* ثم **`LinearRegression()`** لتدريب النموذج الخطي على هذه الميزات.

> **ملاحظة:** استخدام **`PolynomialFeatures(degree=2)` + `LinearRegression()`** يسمى **Polynomial Regression** (وهو امتداد مباشر لـ **Multiple Linear Regression**).

---

### ج) قصّ التوقعات السالبة (Prediction Clipping)
في اختبارات النماذج الخطية، أنتج النموذج **37 توقعاً سالباً** (و**49** توقعاً أقل من `5,000` ريال) لبعض السيارات القديمة جداً ذات الممشى العالي.  
**الحل:** تطبيق **Prediction Clipping**:
```python
predicted_price = max(5000.0, raw_prediction)
```
هذا الحل البسيط جعل أقل سعر ممكن منطقياً (`5,000 SAR`) ورفع دقة **`Test R²`** من `0.7904` إلى **`0.8000`**.

---

### د) نتائج مقارنة النماذج (Model Comparison) على نفس بيانات الاختبار (`1,016` سيارة)

| Model (النموذج) | Train R² | Test R² | Adjusted R² | RMSE (SAR) | MAE (SAR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Final Model (`Poly deg=2, Clipped >= 5,000`)** | **`0.8429`** | **`0.8000`** | **`0.7978`** | **`33,248.65`** | **`18,566.28`** |
| Polynomial Regression (`deg=2, raw`) | `0.8362` | `0.7904` | `0.7881` | `34,038.77` | `19,483.25` |
| Ridge (`alpha=1.0`) | `0.7706` | `0.7423` | `0.7395` | `37,738.04` | `21,275.25` |
| Lasso (`alpha=1.0`) | `0.7830` | `0.7290` | `0.7261` | `38,697.92` | `21,280.82` |
| Linear Regression (`deg=1`) | `0.7834` | `0.7265` | `0.7235` | `38,876.87` | `21,475.54` |
| ElasticNet (`alpha=1.0`) | `0.3629` | `0.4316` | `0.4253` | `56,050.91` | `33,766.56` |
| Mean Baseline (`DummyRegressor`) | `0.0000` | `-0.0021` | `-0.0131` | `74,421.34` | `49,387.26` |

#### معنى مقاييس التقييم (Evaluation Metrics):
* **`R² Score`:** نسبة التباين في الأسعار التي يفسرها النموذج (**`0.8000`** = يفسر **80%** من تغير الأسعار — أعلى أفضل).
* **`Adjusted R²`:** نسخة معدّلة من `R²` تأخذ عدد الميزات بعين الاعتبار (**`0.7978`**).
* **`MAE` (Mean Absolute Error):** متوسط الخطأ المطلق بالريال (**`18,566 SAR`** — أقل أفضل).
* **`RMSE` (Root Mean Squared Error):** جذر متوسط مربع الخطأ، يعاقب الأخطاء الكبيرة أكثر (**`33,249 SAR`** — أقل أفضل).

#### لماذا اخترنا `degree=2` بدلاً من `degree=3` أو `4`؟
جرّبنا الدرجات من `1` إلى `5` على **Validation Set**:
* الانتقال من `deg=1` (`0.6616`) إلى `deg=2` (`0.7496`) أعطى **أكبر قفزة** (`+8.8%`).
* بينما `deg=3` و`4` أعطت تحسناً طفيفاً جداً مقابل زيادة تعقيد النموذج وخطر **Overfitting**، و`deg=5` بدأ ينخفض.

---

### هـ) الفرق بين هذا النموذج والنموذج الخطي البسيط السابق
* **`LinearRegression` السابق** (`5,310` صف، بدون Polynomial): `R² = 0.7019` | `RMSE = 33,461` | `MAE = 19,782`.
* **`Polynomial deg=2 Clipped` الحالي** (`5,079` صف): **`R² = 0.8000` (`+9.81%`)** | **`RMSE = 33,249` (`-212 SAR`)** | **`MAE = 18,566` (`-1,216 SAR`)**.

---

### و) نقطة مهمة جداً للمناقشة (Extrapolation Guard)
في النوتبوك، عند إدخال ممشى غير واقعي مثل `10,000,000` كم، توقّع `Polynomial Regression` سعراً خيالياً (`~20.1M SAR`) لأن الدالة التربيعية ($a \cdot Mileage^2$) ترتفع للأعلى خارج نطاق بيانات التدريب!  
لذلك أضفنا **Domain Validation** صارم في `carprice/service.py` و`carprice/config.py`:
* رفض أي `Mileage` خارج `[0, 1,000,000]` كم بكود خطأ **`400 Bad Request`**.
* رفض أي `Year` خارج `[1964, 2022]` بكود **`400`**.
* عرض تنبيه في واجهة **Gradio** إذا كان الممشى أكبر من `500,000` كم.

---

## 4. شرح هيكل الملفات ومقارنتها بمشروع Week 3 (`snapdetect-app`)

حافظنا على **نفس تصميم وبساطة Week 3** بأقل تعديلات ضرورية:

| الملف / المجلد | المقابل في Week 3 | وظيفته |
| :--- | :--- | :--- |
| `car_price_model.ipynb` | *(جديد — ML)* | النوتبوك الكامل للـ **EDA**، التنظيف، مقارنة النماذج، وحفظ `joblib` محلياً |
| `train.py` | `prefetch.py` | سكربت يعيد تدريب وحفظ النموذج والملفات والرسومات بأمر واحد |
| `models/car_price_model.joblib` | `.cache/` (HuggingFace) | الـ **Pipeline** المدرّب والمحفوظ بصيغة **`joblib`** |
| `models/model_metadata.json` | — | معلومات النموذج (`model_id`, `polynomial_degree`, `minimum_price`, `metrics`) |
| `models/brand_models.json` | — | ربط كل شركة بموديلاتها (`Make -> Types`) للقوائم الديناميكية في **Gradio** |
| `models/requirements-model.txt` | — | أرقام إصدارات المكتبات المستخدمة وقت التدريب (`scikit-learn`, `numpy`, ...) |
| `outputs/` | *(جديد — رسومات)* | صور جاهزة للعرض: `heatmap.png`, `model_comparison.png`, `residuals.png`, `top_coefficients.png` |
| `carprice/__init__.py` | `snapdetect/__init__.py` | تعريف `PROJECT_ROOT` و`MODELS_DIR` |
| `carprice/config.py` | `snapdetect/config.py` | كلاس `Settings` (يقرأ متغيرات البيئة `CARPRICE_*` وحدود السنة/الممشى) |
| `carprice/schemas.py` | `snapdetect/schemas.py` | عقود البيانات بـ **Pydantic**: `CarFeatures` (مدخل) و`PredictionResult` (مخرج) |
| `carprice/predictors.py` | `snapdetect/detectors.py` | واجهة **`Protocol`** (`Predictor`) + **`FakePredictor`** للاختبارات + **`SklearnPredictor`** لتحميل `.joblib` مرة واحدة مع `threading.Lock` و`warm_up()` |
| `carprice/service.py` | `snapdetect/service.py` | **`PredictionService`**: يتحقق من المدخلات، يتوقع السعر، يطبق الـ **Clipping** (`>= 5,000 SAR`)، ويسجل سطر **JSONL** |
| `carprice/logs.py` | `snapdetect/logs.py` | **`JsonlLogger`** (مطابق حرفياً لـ Week 3) — يحفظ كل طلب في `logs/requests.jsonl` |
| `carprice/api.py` | `snapdetect/api.py` | تطبيق **FastAPI**: `lifespan` لتحميل النموذج مرة واحدة، `middleware` لـ **`X-Request-ID`**، ومسار `POST /predict` + تركيب **Gradio** على `/ui` |
| `carprice/ui.py` | `snapdetect/ui.py` | واجهة **Gradio** تستدعي نفس `PredictionService` وتدعم تحديث الموديل تلقائياً عند تغيير الشركة + أمثلة جاهزة |
| `try_predictor.py` | `try_detector.py` | سكربت اختبار سريع على 4 سيارات سعودية (منها سيارة قديمة تُظهر عمل الـ Clipping) |
| `tests/` | `tests/` | اختبارات **`pytest`** الآلية باستخدام `FakePredictor` (تتحقق من `POST /predict`، القصّ، `X-Request-ID`، رفض `10M km`، والـ JSONL log) |

---

## 5. طريقة التشغيل على أي جهاز (Windows)

### المتطلبات المسبقة
* وجود أداة **`uv`** (نفس المستخدمة في Week 3).
* **ملاحظة:** مجلد `models/` مرفق جاهز داخل الملف المضغوط، يعني **ما تحتاج تعيد التدريب** إلا لو حبيت!

### الخطوات في Command Prompt (`cmd`)

1. فك ضغط الملف المضغوط، ثم ادخل للمجلد *(لاحظ استخدام `/d` إذا كان على قرص `D:`)*:
```cmd
cd /d D:\E\Tuwaiq_project\Week4
```

2. تثبيت المكتبات وإنشاء البيئة الافتراضية `.venv` (مرة واحدة فقط):
```cmd
uv sync
```

3. تشغيل التطبيق (**FastAPI + Gradio**):
```cmd
uv run python -m uvicorn carprice.api:create_app_with_ui --factory --port 8000
```

4. افتح في المتصفح:
* **واجهة Gradio التفاعلية:** `http://127.0.0.1:8000/ui`
* **توثيق الـ API (Swagger):** `http://127.0.0.1:8000/docs`

### أوامر إضافية مفيدة
* **تجربة النموذج من الطرفية (CLI):**
  ```cmd
  uv run python try_predictor.py
  ```
* **تشغيل الاختبارات (`pytest`):**
  ```cmd
  uv run python -m pytest -q
  ```
* **إعادة التدريب وتوليد الرسومات من الصفر (اختياري):**
  ```cmd
  uv run python train.py
  ```

---

## 6. مثال على طلب API واستجابته (`POST /predict`)

**Request JSON:**
```json
{
  "make": "Toyota",
  "car_type": "Camry",
  "year": 2019,
  "origin": "Saudi",
  "color": "White",
  "options": "Full",
  "engine_size": 2.5,
  "fuel_type": "Gas",
  "gear_type": "Automatic",
  "mileage": 65000,
  "region": "Riyadh"
}
```

**Response JSON:**
```json
{
  "request_id": "abc123...",
  "model_id": "saudi-used-cars-polynomial-deg2-v1",
  "predicted_price_sar": 101638.45,
  "was_clipped": false,
  "latency_ms": 6.6,
  "input_features": { ... }
}
```
