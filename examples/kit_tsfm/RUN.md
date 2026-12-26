# Optional KIT SHAP4TSFMs adapter replay (Linux x86_64, Python3.12)
Run from this folder (`examples/kit_tsfm`). This example requires independently obtaining the MIT source and public UCI data; neither restricted KIT data nor any model/data bytes are packaged.
```sh
git clone --filter=blob:none --no-checkout https://github.com/KIT-IAI/SHAP4TSFMs.git kit-source
mkdir -p source
git -C kit-source show f63e2f2bd17542bf5bf8fb302fa4f7fc0fec07af:src/chronos-2-subseries.py > source/chronos-2-subseries.py
git -C kit-source show f63e2f2bd17542bf5bf8fb302fa4f7fc0fec07af:LICENSE > source/LICENSE
curl -fL --proto '=https' 'https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip' -o appliances.zip
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-ridge.txt
PYTHONPATH=../.. python replay.py
PYTHONPATH=../.. python strict_baseline.py
PYTHONPATH=../.. python -m unittest test_tsfm_adapter.py -v
```
For optional actual Chronos-2 CPU:
```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
python -m pip install -r requirements-chronos.txt
mkdir -p chronos-model
rev=915ec4364a8c2ad819c5cbfaf17fb092943969b0
for f in config.json model.safetensors; do
  curl -fL --proto '=https' "https://huggingface.co/amazon/chronos-2/resolve/$rev/$f" -o "chronos-model/$f"
done
sha256sum chronos-model/config.json chronos-model/model.safetensors
# ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031 config.json
# ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42 model.safetensors
export PYTHONPATH=../.. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python replay.py --model chronos-model --model-sha ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42
python strict_baseline.py --model chronos-model --model-sha ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42
```
The CLI normalizes trusted in-memory native KIT dictionary arrays and checks separate observed/expected context. Do not load untrusted pickle. Output aggregate and one rendered derived example only, no source time series. The optional CPU replay verifies exact model and config hashes before inference; caller-provided artifact metadata outside the replay still needs independent verification. External model/data license source links in REPORT.md. Exact numerical results may vary across systems; use tolerances and actual pinned model output, not forced historical numbers. No API/model calls after local weights download.
