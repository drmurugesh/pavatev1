# RepliX — GitHub Pages website

This folder contains the existing RepliX browser interface and its embedded reference data,
packaged as a static website. No Python server, build step, API key or database server is required.

## Publish

1. Create or choose a dedicated GitHub repository for this website.
2. Upload the **contents** of this folder to the repository root (not the ZIP file).
3. Open repository **Settings → Pages**.
4. Choose **Deploy from a branch**, branch **main**, folder **/(root)**, then **Save**.
5. GitHub displays the published site URL in Pages settings after deployment.

For a repository named `replix`, the usual project-site URL is
`https://YOUR-USERNAME.github.io/replix/`.

GitHub instructions: https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site

## Pages

| File | Function |
| --- | --- |
| index.html | RepliX comparator; default home page |
| dashboard.html | Experiment planning and repository matcher |
| help.html | Existing help/manual |
| platforms.html | GPL information and associated GDS/GSM metadata |
| reference-explorer.html | Reference stability explorer |

## Preview locally

Open `index.html` directly in a browser, or run `python3 -m http.server 8000`
from this folder and visit http://localhost:8000/.

## Provenance

This package preserves the existing interface's analysis logic and embedded historical
reference data. It does not incorporate the new master reconstruction or the ongoing
gene-expression exports. `source_manifest.json` records the original HTML filenames
and their SHA-256 digests. Only local navigation and home-page links were adapted.

Calculations execute in the browser; no new upload service, API or telemetry is added.
Review and update the reference data and scientific claims alongside the manuscript revision.
The existing project's MIT license is included unchanged.


## Small-file upload package

Reference arrays are split into small JavaScript files in `assets/`. Upload the
HTML files AND the entire `assets` folder, preserving that folder name. Extract
the ZIP locally first; uploading a ZIP does not publish its contents as a site.
All website files are below 1 MB. If GitHub limits the number of files in an
upload, upload the root files first and the assets folder in a second upload.
Scripts load synchronously in their original order; data records and application
logic are preserved. No external library, fetch API or build step is required.
