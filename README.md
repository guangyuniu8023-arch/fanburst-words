# fanburst-words (扇形爆字)

In-app Agent skill: 23-node rounded bold radial word burst anchored above subject crown with local-luminance adaptive colors (扇形爆字, 30fps 3.53s MP4)

- **Effect ID**: `b5-v14`
- **Output**: MP4 852×1136 · 3.53s
- **In-App Compliant**: 100% offline deterministic rendering (Python stdlib + Pillow + NumPy + ffmpeg), bundled OFL fonts, zero external APIs or runtime downloads, validated with `creation-skill-creator` 7-gate strict preflight (`0 errors, 0 warnings`).

## Quick Usage

See [SKILL.md](SKILL.md) for the full in-app execution contract and [references/params.md](references/params.md) for all JSON parameters.

```bash
python3 scripts/render.py --out outputs --config-json '{"source": "input.jpg"}'
```

## License

MIT (see [LICENSE](LICENSE); bundled fonts licensed under SIL OFL 1.1 in `assets/fonts/OFL.txt`).
