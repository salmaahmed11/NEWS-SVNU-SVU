# دليل نشر المشروع على Streamlit Community Cloud

## أولًا: الملفات التي أُضيفت

| الملف | وظيفته |
|---|---|
| `streamlit_app.py` | واجهة الموقع (الملف الرئيسي الذي يشغّله Streamlit) |
| `search_engine.py` | محرك البحث (نفس منطق `api.py` بدون FastAPI) |
| `requirements.txt` | المكتبات المطلوبة (تم تحديثه لـ Streamlit) |
| `requirements-api.txt` | مكتبات نسخة FastAPI القديمة (إن احتجتها) |
| `.streamlit/config.toml` | إعدادات Streamlit |
| `.gitignore` | يمنع رفع الملفات غير الضرورية |

وتم تعديل سطر واحد في `api.py` ليقرأ ملفات البيانات من المجلد الرئيسي (كان يبحث عن مجلد `data/` غير موجود).

## ثانيًا: التجربة على جهازك أولًا

```bash
cd News_Team
python -m venv .venv
source .venv/bin/activate        # على ويندوز: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

يفتح الموقع على http://localhost:8501 . أول تشغيل يحمّل نموذج التضمين (حوالي 470 ميجابايت) فيحتاج إنترنت وبعض الوقت.

## ثالثًا: الرفع إلى GitHub

1. أنشئ حسابًا على https://github.com ثم اضغط **New repository**.
2. اختر اسمًا (مثل `svu-news-search`)، واجعله **Public** (الخطة المجانية في Streamlit تتطلب غالبًا مستودعًا عامًا، أو اربط حسابك لمستودع خاص).
3. لا تُنشئ README أو .gitignore من الموقع (موجودان عندك).
4. من داخل مجلد `News_Team` نفّذ:

```bash
git init
git add .
git commit -m "Add Streamlit app"
git branch -M main
git remote add origin https://github.com/USERNAME/svu-news-search.git
git push -u origin main
```

استبدل `USERNAME` باسم حسابك. تأكد أن الملفات الآتية موجودة في المستودع (لأن التطبيق يقرأها): `streamlit_app.py`، `search_engine.py`، `requirements.txt`، `all_full_news.json`، `chunk_embeddings.npy`.

> ملاحظة: الملف `svu_news_cleaned (1).json` حجمه حوالي 7.8 ميجابايت، وهو مقبول في GitHub، لكن التطبيق لا يحتاجه. يمكنك حذفه من المستودع لتخفيف حجمه.

## رابعًا: النشر على Streamlit Community Cloud

1. ادخل https://share.streamlit.io وسجّل الدخول بحساب GitHub.
2. اسمح لـ Streamlit بالوصول إلى مستودعاتك عند الطلب.
3. اضغط **Create app** ثم اختر **Deploy a public app from GitHub**.
4. املأ الحقول:
   - **Repository**: `USERNAME/svu-news-search`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`  (أو `News_Team/streamlit_app.py` إن رفعت المجلد الأب كاملًا)
   - **App URL**: اختر عنوانًا مخصصًا إن أردت.
5. من **Advanced settings** يمكنك اختيار نسخة Python (يُفضّل 3.11 أو 3.12) وإضافة Secrets (لا نحتاج أي أسرار في هذا المشروع).
6. اضغط **Deploy**. ستظهر شاشة سجلات (Logs): تثبيت المكتبات ثم تحميل النموذج. قد يستغرق أول نشر عدة دقائق.
7. عند الانتهاء يظهر الموقع على رابط مثل `https://your-app.streamlit.app` ويمكنك مشاركته.

## خامسًا: التحديث والإدارة

- أي `git push` جديد إلى الفرع `main` يحدّث الموقع تلقائيًا.
- من قائمة **Manage app** (أسفل يمين الموقع) ترى السجلات، أو تعيد التشغيل **Reboot app**.
- إن غيّرت ملف البيانات `all_full_news.json` فاحذف `chunk_embeddings.npy` واحذف نسخته من GitHub أيضًا ليُعاد بناؤه، أو أنشئه محليًا وارفعه (الأفضل، لأن القرص السحابي قد لا يُحفظ).
- التطبيق ينام بعد فترة من عدم الاستخدام، وأول زيارة بعدها تكون أبطأ لإعادة تحميل النموذج. هذا طبيعي في الخطة المجانية.

## سادسًا: حل المشاكل الشائعة

| المشكلة | الحل |
|---|---|
| `This app has gone over its resource limits` | النموذج و torch يستهلكان ذاكرة. اضغط Reboot، وإن تكررت فاستخدم Hugging Face Spaces أو Render أو خادم خاص. |
| فشل تثبيت المكتبات / بطء شديد | غالبًا بسبب حجم `torch`. جرّب اختيار Python 3.12 من Advanced settings. |
| `ModuleNotFoundError` | تأكد أن المكتبة مكتوبة في `requirements.txt` ثم أعد النشر. |
| `FileNotFoundError: all_full_news.json` | تأكد أن الملف مرفوع بنفس الاسم وفي نفس مجلد `streamlit_app.py`. |
| Main file path خاطئ | يجب أن يطابق مكان الملف داخل المستودع تمامًا. |
| أول فتح بطيء جدًا | تحميل النموذج لمرة واحدة، يُخزَّن بعدها عبر `st.cache_resource`. |

## سابعًا: ماذا عن واجهة FastAPI؟

Streamlit يعرض واجهة ويب فقط، ولا يشغّل `api.py` (نقاط `/ask` و`/search`). إن احتجت API للربط مع تطبيق آخر فانشره بشكل منفصل على Render أو Railway أو Hugging Face Spaces بالأمر:

```bash
pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port $PORT
```
