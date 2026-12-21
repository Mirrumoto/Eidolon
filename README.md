# Eidolon

A Desktop app for Eidolon, a text-to-3D character pipeline that runs entirely on your own computer. Describe a character, get a three-view character sheet and a 3D model.

## Requirements

- Windows 10 or 11
- NVIDIA RTX 20-series or newer, or AMD Radeon RX 7000 series, with at least 12 GB of video memory
- Tens of gigabytes of free disk space for model downloads

## Use

Double-click `Eidolon Setup.cmd` (it opens `dist\EidolonSetup.exe`, or runs from source if the exe has not been built). The wizard checks your hardware, lets you pick the image style and an optional chat assistant, then downloads and installs everything. Afterwards, use the Eidolon shortcut it creates.

To try another image model later, click the model name at the top of the app (or **••• > Image models...**). Every model is listed; any that need more video memory than your card has are greyed out. Models you have not installed are downloaded when you pick them, and you can switch back at any time.

## Development

```
python -m venv .venv
.venv\Scripts\pip install -e .[dev]

python launcher.py                    # setup wizard
python launcher.py --simulate amd-24  # wizard with fake hardware, nothing installed
python launcher.py --app --install-dir <dir>   # desktop app for an existing install
python launcher.py --detect           # print detected hardware as JSON

pytest                                # tests
pyinstaller build.spec --noconfirm    # builds dist\EidolonSetup.exe
```
