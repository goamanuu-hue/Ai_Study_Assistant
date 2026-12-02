# AI Study Assistant

Supports:
- PDF files (text-based PDFs)
- Public website URLs
- Images and scanned-page images via OCR
- DOCX and TXT files
- CSV and Excel spreadsheets
- Summaries, important points, exam questions, MCQs, topic explanations, dataset analysis, and source-grounded Q&A
- PDF-grounded conceptual Q&A with evidence retrieval, coverage checks, page references, and expandable source passages

## PDF-grounded question answering

The PDF tutor uses only PDFs selected in **Review sources**; other PDFs that are not
selected, other file types, websites, and previous chats are excluded. It retrieves
overlapping passages from selected PDFs and asks the configured Groq model to assess
semantic relevance and coverage before responding. Answers are marked fully covered,
partially covered, or not covered. The **View PDF Sources** expander displays the exact
extracted passage and its PDF page when available. PDFs without selectable text are
reported during upload and cannot be used by the tutor. Each tutor question uses one
Groq request for the coverage decision and answer.

## Groq configuration

The app uses the official Groq Python SDK through the centralized `ai_service.py`
module. Set both variables in `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Create an API key in GroqCloud. Choose a currently available text-generation model from
the [Groq models list](https://console.groq.com/docs/models). The app checks the selected
model against the live model list before its first generation request and gives a
friendly configuration error if it is unavailable. API failures, timeouts, and rate
limits are reported without exposing raw traces or the API key. Token usage is retained
when the API returns it.

## Setup (Windows / VS Code)

1. Install Python 3.11 or newer.
2. Open this folder in VS Code.
3. In the terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Create or edit `.env` and set `GROQ_API_KEY` and `GROQ_MODEL` using the names in
   `.env.example`. If `.env` already exists, preserve other project settings.
5. Start the app:

```powershell
python -m streamlit run app.py
```

## OCR setup for images

The Python package `pytesseract` is a wrapper; it also needs the Tesseract OCR application installed on Windows. Install Tesseract, then make sure `tesseract.exe` is on PATH. Restart VS Code after changing PATH.

Scanned PDFs are not OCRed automatically in this starter version. If a PDF has no selectable text, export its pages as images and upload those images. A later version can add automatic PDF-to-image OCR.

## UI customization

- Theme colors and font: `.streamlit/config.toml`
- Layout styling (cards, buttons, spacing): `assets/style.css`
- App logo: `assets/logo.svg`

The navy and gray palette is shared across the Streamlit theme and custom styles. To change the accent color, update `--accent` in `assets/style.css` and `primaryColor` in `.streamlit/config.toml`.

## Notes

- Website extraction works only for public pages that allow direct requests; login-protected or JavaScript-heavy sites may not work.
- Spreadsheet analysis uses a bounded sample to prevent extremely large inputs.
- Other study tools use a bounded combined source context. The PDF tutor instead retrieves
  passages from the selected PDF, including for large documents.
- Do not commit `.env` or expose your API key.

## Tests

Run the PDF retrieval and evidence-validation tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For a manual end-to-end check, set a valid Groq key and model, then upload a text-based PDF, select it in **Review sources**,
and try:

1. A direct question answered in the PDF.
2. A conceptual question whose evidence spans multiple pages or sections.
3. The same concept phrased differently from the PDF.
4. A question with some, but not all, requested details in the PDF.
5. An unrelated question.
6. A question about a well-known topic absent from the PDF.
7. A request for an example absent from the PDF.
8. A question with no PDF selected or uploaded.

Cases 5–8 should not receive outside information. Case 4 should identify the missing
details. Automated tests mock Groq responses to verify evidence gating, service behavior,
and error handling; they do not certify live API behavior.
