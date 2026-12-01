# Publishing Guide: PyPI (`orbit-x2v`) + Comfy Registry + ComfyUI-Manager

## 1. Publish `orbit-x2v` to PyPI

### Option A: PyPI Trusted Publishing via GitHub Actions (Recommended — zero long-lived tokens!)

The workflow `.github/workflows/publish-pypi.yml` is already included in `OrbitX2V` (`id-token: write`, no named environment required).

1. On PyPI → **Your account → Publishing → Add a new pending publisher → GitHub** tab, fill in:
   - **PyPI Project Name**: `orbit-x2v`
   - **Owner**: `OrientLuna`
   - **Repository name**: `OrbitX2V`
   - **Workflow name**: `publish-pypi.yml`
   - **Environment name**: *(leave blank)*
2. Commit and push `.github/workflows/publish-pypi.yml` (plus updated `pyproject.toml` and `MANIFEST.in`) to `OrientLuna/OrbitX2V` `main`.
3. Either **Publish a GitHub Release** (e.g. `v0.3.0`) or manually run **Actions → Publish orbit-x2v to PyPI → Run workflow**.
   GitHub builds the wheel/sdist cleanly in CI and publishes directly to `https://pypi.org/project/orbit-x2v/` via OIDC without storing any password or token!

### Option B: Manual Upload with `twine` (`dist/` already built locally)

Local builds (`orbit_x2v-0.3.0.tar.gz` and `orbit_x2v-0.3.0-py3-none-any.whl`) are in `dist/`.
```bash
pip install --upgrade twine
twine check dist/*
twine upload dist/*
# Username: __token__
# Password: <your pypi-... API token>
```

Verify installation:
```bash
pip install --upgrade orbit-x2v
orbit-x2v --help
```

---

## 2. Publish `ComfyUI-OrbitX2V` to GitHub & Comfy Registry

Once `orbit-x2v==0.3.0` is live on PyPI:
1. Push the standalone `ComfyUI-OrbitX2V` directory to `git@github.com:OrientLuna/ComfyUI-OrbitX2V.git` (`main` + tag `v0.3.0`).
2. Register publisher `orientluna` at [registry.comfy.org](https://registry.comfy.org), create an API key, and store it as GitHub Actions Secret `REGISTRY_ACCESS_TOKEN` in `OrientLuna/ComfyUI-OrbitX2V`.
3. Trigger `.github/workflows/publish.yml` (or bump `version` in `pyproject.toml` on `main`). Users can then install via `comfy node install comfyui-orbitx2v` or ComfyUI-Manager!

---

## 3. Register in `ComfyUI-Manager` (`custom-node-list.json`)

See `ComfyUI-OrbitX2V/PUBLISHING.md` for the ready-to-paste `custom-node-list.json` PR block for `ltdrdata/ComfyUI-Manager`.
