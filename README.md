# SalesIQ — Sales Prediction Website

A browser-based sales dashboard built from the standalone HTML provided for this project. Upload a CSV or Excel sales file to view historical performance, a seven-day forecast, product or category summaries, and generated business insights.

## Run the website

Open [`index.html`](index.html) in a modern browser, or serve this folder locally:

```bash
python -m http.server 8000
```

Then visit <http://localhost:8000>.

The site runs in your browser. Uploaded files are processed locally and are not sent to a server. Chart.js and SheetJS are loaded from public CDNs, so an internet connection is needed for those libraries.

## Upload format

Upload a `.csv`, `.xlsx`, or `.xls` file with a numeric sales or revenue column and a date column. The website lets you choose the correct columns if they are not detected automatically. Product, category, and region summaries are shown when matching columns are present.

The forecast uses a simple linear trend with weekday seasonality when enough history is available. It is an estimate based on the uploaded data, not a guarantee or a substitute for business judgment.
