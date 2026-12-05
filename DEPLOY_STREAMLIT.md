# Deploy the ECG demo on Streamlit Community Cloud

Use these settings in the Streamlit deployment form:

- Repository: `vzyhug/CNTT-KLCN163`
- Branch: `streamlit-demo`
- Main file path: `src/app/streamlit_app.py`
- Advanced settings / Python version: **3.11**

The deployment branch contains the same 3600-point app, 112 representative held-out
QTDB pairs (14 records, 8 segments per record, 2 per noise-intensity bin), and the existing EMA inference checkpoint.
It uses ordinary Git files, without Git LFS, dataset reconstruction, training
checkpoints or GPU packages. The full research repository remains on `main`.

`src/app/requirements.txt` is the app-specific CPU dependency file; Streamlit Cloud
selects it before the root requirements file. For local use:

```bash
pip install -r src/app/requirements.txt
streamlit run src/app/streamlit_app.py
```

For an existing failed app, change its deployment branch to `streamlit-demo` and
select Python 3.11 (redeploy if required). Inspect Manage app / Logs if a failure
remains; a missing repository or permissions error requires selecting the correct
GitHub account and granting Streamlit access to this repository.

The research working checkout is `CNTT-KLCN163-publish`, beside the original
`phase1` checkout. The original checkout still has `origin` pointing to `phase1`;
commits there are not automatically published to `CNTT-KLCN163`.

Official documentation:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
