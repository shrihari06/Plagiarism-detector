# Web-Based Plagiarism Detection System (Flask + NLP) - Multi Source Upload

## Default Admin
- Email: admin@demo.com
- Password: admin123

## Supported uploads
- Source documents: PDF, DOCX, TXT (multiple)
- Original: paste text OR upload PDF/DOCX/TXT

> Note: PDF extraction works for text-based PDFs. Scanned image PDFs require OCR.

## Run
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open: http://127.0.0.1:5000
