# Fejlesztési folyamat

Ebben a fájlban leírom, milyen lépésekben készült el a Snake ágens, és mi miért került bele.

## 1. A játék megismerése

Először azt néztem meg, hogyan kommunikál a játék az ágenssel. A kapott példaszerver és a játék kódja alapján:

- A kígyó nemcsak evéskor nő, hanem időnként magától is.
- AI módban a játék folyamatosan elküldi az állapotát (`POST /state`), és lekéri a következő irányt (`GET /move`).
- Az állapotban csak a fej, a kaja, az irány, a pontszám, a hossz és a fej melletti négy mező szerepel, a kígyó teste nem.

## 2. Az ágens alapjai

- Az API-t FastAPI-val írtam meg (`api.py`). A játék a két kérést egyszerre küldi, de a `GET` néha előbb ér oda, ezért az API röviden megvárja hozzá a `POST`-ot.
- Mivel a játék nem küldi el a testet, a `tracker.py` a fej útjából rakja össze: a test mindig a fej utolsó *hossz* darab pozíciója. A növekedést is követi, mert csak akkor marad foglalt a farok mezője.
- A visszafejtett testet a tracker minden lépésben összeveti a játék által küldött négy szomszédos mezővel.

## 3. A háló tanítása

- A tanításhoz sok játék kellett, ezért a játék szabályait Pythonban is megírtam (`rl/simulator.py`), és erre egy tanító környezetet építettem (`rl/env.py`).
- A háló a pályát 6 rétegű képként kapja meg (fal, fej, test, kaja, hossz, növekedés), úgy elforgatva, hogy a kígyó mindig felfelé haladjon. Három lépés közül választ: balra, egyenesen vagy jobbra (`features.py`).
- A háló egy kis konvolúciós háló (`rl/network.py`). A tanításhoz MaskablePPO-t használtam (`rl/train.py`), ami a halálos lépéseket eleve kizárja.
- Jutalom: kaja +1, halál −1, a kajához közeledésért kis plusz, a távolodásért kis mínusz. Ha a kígyó 600 lépésig nem eszik, a játék véget ér.
- A tanítást Google Colabon, L4 GPU-val futtattam a `training/colab_train.ipynb` notebookkal, 30 millió lépésig. Közben kétszer mentésből folytattam, 20 és 22 millió lépésnél.
- Félmillió lépésenként a háló tesztjátékokat játszott, és a legjobb eredményű változat mentődött el. Ebből készült a `models/policy.onnx` (`rl/export.py`), így a Docker image-ben nincs szükség PyTorch-ra.
- A tanulási görbét a letöltött naplókból a `training/learning_curve.py` scripttel rajzoltam meg.

## 4. Kipróbálás a valódi játékkal

A valódi játékban két dolog derült ki, amire a tanítás nem készítette fel a hálót:

- A játék a választ néha késve kapja meg, ezért egy kanyar ilyenkor csak egy lépéssel később hajtódik végre. Erre készült a `timing.py`: az ágens a kérések érkezési idejéből megtanulja, mikor késik a válasz, és ilyenkor a következő pozícióra dönt. Ha a becslés az utolsó tíz kanyarból legalább háromszor téved, újratanulja.
- A háló néha zsákutcába vezette a kígyót. Ezért a háló elé egy biztonsági szűrőt tettem (`safety.py`), ami kiveszi a halálos és a zsákutcába vezető lépéseket. A maradékból a háló legjobbra értékelt lépése lesz a válasz.

## 5. Docker

- Az ágens egy `python:3.12-slim` alapú Docker image-ben fut, a függőségek a `requirements.txt`-ben vannak.
- A `docker-compose.yml` a `127.0.0.1:5000` címre teszi ki az ágenst, mert a játék alapból ezt a címet használja.

## 6. Felhasznált eszközök

VS Code, Python, FastAPI, NumPy, ONNX Runtime, PyTorch, Gymnasium, Stable-Baselines3 és sb3-contrib, TensorBoard, Matplotlib, Docker, Google Colab
