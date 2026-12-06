# Snake MI-ágens

Python ágenst készítettem a Snake játékhoz. A kígyót egy konvolúciós neurális háló irányítja, amelyet megerősítéses tanulással (MaskablePPO) tanítottam be Google Colabon. Az ágenst Dockerben futó REST API-ként valósítottam meg FastAPI-val.

A fejlesztés folyamatát a [DEVELOPMENT.md](DEVELOPMENT.md) fájlban írtam le.

## 1. Működés

- A játék elküldi az állapotát (`POST /state`), és lekéri a következő irányt (`GET /move`). A válasz egy betű: `w`, `a`, `s` vagy `d`.
- A játék csak a kígyó fejét küldi el, a testét nem, ezért a testet a fej útjából raktam össze.
- A pályát képként adtam a hálónak, ami három lépés közül választ: balra, egyenesen vagy jobbra.
- A háló elé egy biztonsági szűrőt tettem, ami kiveszi a halálos és a zsákutcába vezető lépéseket.
- A játék a választ néha késve kapja meg, ezért az ágens figyeli a kérések időzítését, és ilyenkor a következő pozícióra dönt.

## 2. Fájlok

- `src/snake_agent/api.py`: REST API (`POST /state`, `GET /move`)
- `src/snake_agent/agent.py`: döntési ciklus
- `src/snake_agent/tracker.py`: a kígyó testének visszafejtése
- `src/snake_agent/timing.py`: a késés kezelése
- `src/snake_agent/features.py`: a háló bemenete
- `src/snake_agent/safety.py`: biztonsági szűrő
- `src/snake_agent/policy.py`: a háló futtatása
- `src/snake_agent/game.py`: a játék állandói
- `src/snake_agent/rl/`: a háló tanítása
- `models/policy.onnx`: a betanított háló
- `training/`: a Colab notebook, a tanítás naplói, a tanulási görbe és az azt rajzoló script

## 3. A háló tanítása

A tanításhoz a játék szabályait Pythonban is megírtam, így a háló sok játékot gyorsan le tudott játszani. Kaja után jutalmat, halál után büntetést kapott. A tanítást a `training/colab_train.ipynb` notebookkal futtattam Google Colabon, L4 GPU-val. A kész hálót ONNX formátumba mentettem (`models/policy.onnx`), a tanítás naplóit pedig a `training/logs/` mappába töltöttem le.

A tanulási görbét ezekből a naplókból a `training/learning_curve.py` scripttel rajzoltam:

```bash
pip install matplotlib tensorboard
python training/learning_curve.py
```

![Tanulási görbe](training/tanulasi_gorbe.png)

## 4. A projekt futtatása

### Követelmények

- Windows és Docker Desktop
- A Snake játék (`Snake-first_try.exe`), a repó Releases oldaláról tölthető le

### Indítás

```bash
docker compose up -d --build
```

Ellenőrzés: a `http://127.0.0.1:5000/health` címen `{"status":"ok"}` jelenik meg.

Ezután a játékban a `2`-es menüpontot (AI játék) kell választani, és Enterrel indul a játék. Leállítás: `docker compose down`.
