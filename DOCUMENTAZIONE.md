# Face ID — Documentazione Tecnica Completa

## Indice

1. [Panoramica del Progetto](#1-panoramica-del-progetto)
2. [Architettura del Sistema](#2-architettura-del-sistema)
3. [Componenti Principali](#3-componenti-principali)
4. [Tracking Posizioni e Mappa](#4-tracking-posizioni-e-mappa)
5. [Flusso Dati End-to-End](#5-flusso-dati-end-to-end)
6. [Sicurezza della Web UI](#6-sicurezza-della-web-ui)
7. [Stack Tecnologico](#7-stack-tecnologico)
8. [Conformità GDPR](#8-conformità-gdpr)
9. [Configurazione e Deploy](#9-configurazione-e-deploy)
10. [Strumentazione delle Prestazioni](#10-strumentazione-delle-prestazioni)
11. [Modalità di Validazione (esperimenti)](#11-modalità-di-validazione-esperimenti)
12. [Bot Telegram](#12-bot-telegram)
13. [Containerizzazione](#13-containerizzazione)
14. [Argomenti da Studiare per la Presentazione](#14-argomenti-da-studiare-per-la-presentazione)

---

## 1. Panoramica del Progetto

Sistema di riconoscimento facciale in tempo reale con interfaccia web. Acquisisce il video da una o più camere, rileva i volti, li confronta con un database di persone iscritte, mostra i risultati live nel browser e **traccia la posizione dei soggetti identificati nel tempo**, proiettandola su una planimetria della stanza.

**Funzionalità principali:**

- Rilevamento e riconoscimento volti in tempo reale (~25 FPS)
- Accelerazione GPU tramite CUDA (NVIDIA), fallback automatico su CPU
- Web UI per monitoraggio, iscrizione e gestione persone
- Tracking della posizione nel tempo (storico + mappa live) con due modalità di calibrazione camera
- Embedding biometrici cifrati a riposo (AES-128-CBC + HMAC-SHA256)
- Autenticazione opzionale della Web UI, guard CSRF e security headers
- Conformità GDPR: consenso, data retention, diritto all'oblio

---

## 2. Architettura del Sistema

```text
┌─────────────────────────────────────────────────────────────────┐
│                         main.py                                  │
│  Orchestrator: avvia camera threads, pipeline, Flask server      │
└──────────────────────────┬──────────────────────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐
  │ CameraStream │  │FaceIdPipeline│  │   Flask (web/)   │
  │  (thread)    │  │  (thread)    │  │  (daemon thread) │
  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘
         │                 │                    │
         │  frame BGR      │  results +         │  MJPEG / SSE / REST
         └────────────────►│  posizioni mappa   │  mappa / calibrazione
                           │◄───────────────────┤ broadcaster
                           │                    │  (thread-safe bridge)
                    ┌──────▼──────┐             │
                    │  Database   │             │
                    │  SQLite /   │             │
                    │  PostgreSQL │             │
                    └─────────────┘             ▼
                                        ┌──────────────┐
                                        │   Browser    │
                                        │ dashboard ·  │
                                        │ mappa live · │
                                        │ calibrazione │
                                        └──────────────┘
```

### Struttura cartelle

```text
Face-recognition-Computer-Vision/
├── config/
│   └── settings.py          # Configurazione centralizzata (Pydantic)
├── core/
│   ├── camera.py            # Acquisizione video threaded (webcam + RTSP)
│   ├── detector.py          # Rilevamento volti (SCRFD) + embedding ArcFace
│   ├── recognizer.py        # Matching embedding (cosine distance, matrice precalcolata)
│   ├── geometry.py          # Omografia + calibrazione polare (distanza dal viso)
│   └── pipeline.py          # Pipeline: detect → recognize → log → proiezione mappa
├── database/
│   ├── models.py            # Person, FaceTemplate, RecognitionEvent,
│   │                        #   PositionLog, CameraCalibration
│   ├── session.py           # Engine SQLAlchemy + context manager
│   └── repository.py        # CRUD, traiettorie, calibrazioni
├── privacy/
│   ├── crypto.py            # Cifratura Fernet + guard chiave placeholder
│   └── retention.py         # Pulizia automatica dati scaduti (GDPR Art. 5)
├── ui/
│   └── display.py           # Annotazione frame OpenCV + FPS counter
├── web/
│   ├── app.py               # Flask: stream, SSE, enrollment, mappa, calibrazione
│   ├── broadcaster.py       # Bridge thread-safe con conteggio viewer
│   └── static/
│       ├── index.html       # Dashboard (Tailwind CSS + Vanilla JS)
│       ├── calibrate.html   # Pagina calibrazione con live feed
│       └── maps/            # Planimetria caricata
├── scripts/
│   ├── init_db.py           # Creazione tabelle (idempotente)
│   ├── enroll.py            # Iscrizione persona da CLI
│   └── delete_person.py     # Cancellazione dati biometrici (GDPR Art. 17)
└── main.py                  # Entry point
```

---

## 3. Componenti Principali

### 3.1 Acquisizione Video — `core/camera.py`

`CameraStream` apre una webcam locale (indice intero) o telecamera IP (URL RTSP) in un thread separato per non bloccare la pipeline.

**Meccanismo:**

- Thread daemon legge frame in loop continuo
- Coda interna `maxsize=2`: scarta i frame più vecchi se la pipeline è lenta (evita accumulo)
- Per RTSP: riconnessione automatica fino a 30 tentativi, con ritardo fisso di 2 s tra un tentativo e l'altro

**Perché un thread separato?**
`cv2.VideoCapture.read()` è bloccante: senza thread, ogni chiamata aspetterebbe il frame successivo dalla camera, introducendo latenza variabile e bloccando tutto il resto del programma.

---

### 3.2 Rilevamento e Embedding — `core/detector.py`

Usa **InsightFace** con il pacchetto di modelli **buffalo_l** (detection **SCRFD** + recognition **ArcFace**).

**Due fasi:**

1. **Face Detection** (SCRFD — *Sample and Computation Redistribution for Face Detection*): localizza i volti nel frame → bbox `(x1, y1, x2, y2)` + 5 landmark facciali
2. **Face Recognition** (ArcFace): estrae l'**embedding**, un vettore di 512 numeri float32 che rappresenta univocamente le caratteristiche del volto

**Embedding ArcFace:**

- Output di una ResNet-100 addestrata con *ArcFace loss* (additive angular margin)
- Già normalizzato L2: `||e|| = 1` → vettore sulla sfera unitaria in 512 dimensioni
- Due volti della stessa persona → embedding vicini; persone diverse → embedding lontani

**GPU vs CPU:**

- Con `USE_GPU=true`: usa `CUDAExecutionProvider` (ONNX Runtime → NVIDIA CUDA)
- Su Windows: le DLL CUDA vengono caricate dai pacchetti `nvidia-*-cu12` installati via pip (il PATH viene aggiornato all'avvio)
- L'inizializzazione del modello è protetta da un lock (più camera-thread potrebbero richiederla in parallelo)
- Speedup tipico: 5-10× rispetto a CPU

**Portata: da cosa dipende la distanza massima a cui un volto viene rilevato**

SCRFD non lavora sul frame originale: lo **inscrive in letterbox** dentro un canvas di
dimensione fissa (`DET_INPUT_WIDTH` × `DET_INPUT_HEIGHT`) e ridimensiona i box all'indietro.
Il fattore di scala è `det_scale = altezza_inscritta / altezza_frame`, quindi un volto alto
`H` px nel frame arriva alla rete a `H · det_scale` px. Il pavimento di rilevabilità della
rete è ~16-20 px (stride minimo 8, anchor base 16).

Tre parametri, in cascata, decidono se un volto lontano sopravvive:

| Parametro | Effetto | Sintomo se troppo alto |
| --- | --- | --- |
| `DET_INPUT_WIDTH/HEIGHT` | Risoluzione a cui la rete vede il frame | Il volto **non viene mai rilevato** (sotto il pavimento della rete) |
| `DET_THRESHOLD` | Confidenza minima del box | Volto rilevato a intermittenza (box che lampeggiano) |
| `MIN_FACE_PX` | Altezza minima **in px del frame originale** | Volto rilevato ma **scartato in silenzio** (nessun box, nessuno "Sconosciuto") |

Fino al 28/07/2026 il canvas era **fisso a 640×640** (hardcoded): su un 1080p in 16:9
l'immagine ci entra come 640×360 (`det_scale = 0.333`, e il 44 % del canvas è padding nero),
quindi **un volto sotto ~50 px reali non veniva proprio visto** e tra 50 e 80 px veniva
scartato da `MIN_FACE_PX=80`. Con una camera grandangolare che inquadra l'intera stanza è
esattamente il caso di un soggetto a 3 m: da qui il default attuale **1280×736**
(16:9, lati multipli di 32) e `MIN_FACE_PX=32`.

> **Vincolo:** entrambi i lati devono essere multipli di 32 — SCRFD costruisce le griglie di
> anchor come `input // stride` con stride fino a 32, e un lato non multiplo disallinea la
> decodifica dei box. `config.settings.snap_det_dim()` arrotonda e limita a 320–1920.

I tre parametri si tarano **a caldo** dalla barra "Rilevamento" della UI
(`GET/POST /api/settings/detection` → `core.detector.apply_detection_settings`): nessun
ricaricamento dei modelli (~9 min sul TX2), i valori vengono persistiti in
`${DATA_DIR}/runtime.env` e finiscono in `session.json` / `PROTOCOL.md` di ogni validazione.
Con il profilo optimized, cambiare la risoluzione fa costruire a TensorRT un motore per la
nuova forma: i primi frame sono lenti, poi resta in cache in `${DATA_DIR}/engines`.

Per misurare quanti pixel è alto un volto alla distanza d'interesse:
`python3 scripts/diag_face_size.py --camera cam3 --frames 3` (dentro il container) fa lo sweep
risoluzione × soglia sul frame live e dice **quale dei tre cancelli** sta scartando il volto.

> **Misure sul campo** (portata reale per modello, e perché alzare la risoluzione *non* alza la
> confidence del riconoscimento): §11.12.

---

### 3.3 Riconoscimento — `core/recognizer.py`

`FaceRecognizer` confronta l'embedding del volto rilevato con tutti gli embedding iscritti nel database.

**Algoritmo:**

```python
# Template: matrice N×512 PRECALCOLATA in load() (non ricostruita a ogni frame)
# Query:    vettore 1×512 (volto da identificare)

cosine_distances = 1 - (template_matrix @ query_embedding)
# dato che tutti i vettori sono normalizzati L2:
# dot product = cosine similarity → distance = 1 - similarity

best_idx = argmin(cosine_distances)
best_distance = cosine_distances[best_idx]
confidence = clamp(1 - best_distance, 0.0, 1.0)   # clamp contro errori float32

if best_distance < MATCH_THRESHOLD:   # default: 0.5
    return (person_id, name, confidence)
else:
    return (None, "Sconosciuto", confidence)
```

**Perché cosine distance?**
Gli embedding ArcFace sono ottimizzati per la similarità coseno. Due embedding della stessa persona hanno cosine similarity tipicamente > 0.6 (distanza < 0.4). `MATCH_THRESHOLD=0.5` è il valore consigliato da InsightFace.

**Performance:** la matrice dei template viene costruita una sola volta al caricamento e scambiata atomicamente (i thread non vedono mai stati misti); il confronto per frame è una singola moltiplicazione matrice-vettore NumPy → O(N×512), veloce anche con centinaia di persone.

---

### 3.4 Pipeline — `core/pipeline.py`

`FaceIdPipeline` orchestra l'intero flusso per ogni frame:

1. **Reload periodico** (ogni 60 s): rilegge dal database gli embedding e le calibrazioni camera. Permette di iscrivere persone e calibrare camere a caldo, senza riavvii
2. **Detect & Encode**: chiama `detect_and_encode(frame)`
3. **Identify**: per ogni volto rilevato, chiama `recognizer.identify(embedding)`
4. **Log eventi**: se la persona è riconosciuta e non è stata loggata negli ultimi 10 s, registra l'evento e aggiorna `last_seen`
5. **Log posizioni**: per ogni soggetto identificato, salva la posizione (bounding box) a cadenza `POSITION_LOG_INTERVAL` e — se la camera è calibrata — la proietta sulla planimetria con smoothing EMA (vedi §4)

**Throttling dei log** (`_LOG_COOLDOWN=10s` per gli eventi, `POSITION_LOG_INTERVAL=1s` per le posizioni): evita di scrivere migliaia di righe al secondo nel database quando una persona è ferma davanti alla camera.

---

### 3.5 Database — `database/`

**Cinque tabelle:**

| Tabella | Scopo |
| --- | --- |
| `Person` | Dati anagrafici: nome, consenso, date |
| `FaceTemplate` | Embedding cifrati (Fernet) |
| `RecognitionEvent` | Log: chi, quando, con quale confidenza, su quale camera |
| `PositionLog` | Posizione nel tempo: centro/dimensione bbox in pixel + coordinate mappa (`world_x/world_y`) |
| `CameraCalibration` | Calibrazione per camera: punti di riferimento + parametri del proiettore (omografia o polare) |

**ORM:** SQLAlchemy v2 con pattern Repository — tutta la logica di accesso ai dati è in `repository.py`, mai SQL grezzo nei moduli di business logic.

**SQLite vs PostgreSQL:** il progetto supporta entrambi tramite `DATABASE_URL`. SQLite non richiede installazioni aggiuntive ed è sufficiente per uso personale/locale; per deployment multi-utente si passa a PostgreSQL cambiando solo la variabile d'ambiente.

**Cancellazione a cascata:** eliminando una `Person` vengono eliminati automaticamente template e traiettorie (`ON DELETE CASCADE`) — requisito per il diritto all'oblio.

---

### 3.6 Cifratura — `privacy/crypto.py`

Gli embedding biometrici non vengono mai salvati in chiaro nel database.

**Schema di cifratura:**

```text
secret_key (stringa)
    → SHA-256 → 32 bytes
    → Base64url encode
    → chiave Fernet valida

Fernet = AES-128-CBC + HMAC-SHA256 + timestamp
```

**Fernet** (dalla libreria `cryptography`) garantisce:

- **Confidenzialità**: AES-128-CBC cifra il payload
- **Integrità**: HMAC-SHA256 previene manomissioni
- **Autenticità**: solo chi conosce la chiave può decifrare

Se `BIOMETRIC_SECRET_KEY` viene ruotata, tutti i template esistenti diventano automaticamente inutilizzabili (le persone devono essere re-iscritte). Se la chiave è **vuota o è ancora il placeholder**, il sistema solleva un errore esplicito e si rifiuta di cifrare: impossibile avviare il trattamento con una chiave non configurata.

---

### 3.7 Web UI — `web/`

**Flask** espone quattro categorie di endpoint:

**MJPEG Streaming** (`/stream/<camera_id>`):
Protocollo multipart/x-mixed-replace — il server invia frame JPEG in sequenza nella stessa connessione HTTP. Il browser li interpreta come video live senza plugin. L'encoding JPEG avviene **solo se c'è almeno un viewer collegato** (conteggio nel broadcaster) e vengono inviati solo i frame nuovi.

**Server-Sent Events** (`/api/events`):
Connessione HTTP long-lived: il server invia eventi JSON ogni volta che viene riconosciuta una persona. Il browser aggiorna la lista riconoscimenti in tempo reale senza polling.

**Enrollment API** (processo stateful in 3 step):

1. `/api/enroll/start` — inizializza la sessione con nome (validato) e numero campioni
2. `/api/enroll/capture` — cattura e analizza un frame dal broadcaster (senza aprire una seconda connessione alla camera)
3. `/api/enroll/save` — media degli embedding, **rinormalizzazione L2** e salvataggio cifrato

**Mappa e calibrazione:**

- `/api/map` (GET/POST) — lettura/upload della planimetria (validata come immagine, max 10 MB)
- `/api/calibration/<camera>` (POST) — salva la calibrazione (polare od omografia)
- `/api/calibration/<camera>/sample` (POST) — cattura un campione per la calibrazione polare
- `/api/positions/map` — ultima posizione sulla mappa per ogni persona
- `/api/persons/<id>/trajectory` — storico posizioni di un soggetto
- `/calibrate` — pagina di calibrazione guidata con **video live** della camera

**Broadcaster** (`web/broadcaster.py`):
Bridge thread-safe tra i worker thread (che elaborano i frame) e Flask (che li serve al browser). Usa `threading.Lock` per i frame condivisi, `queue.Queue` per gli eventi SSE e tiene il conteggio dei viewer MJPEG per evitare encoding inutile.

---

## 4. Tracking Posizioni e Mappa

### 4.1 Cosa viene salvato

Per ogni soggetto **identificato** (mai per gli sconosciuti), a cadenza configurabile (default 1 punto/s per persona per camera), la pipeline salva in `PositionLog`:

- centro e dimensione del bounding box del volto (pixel) + dimensioni del frame
- coordinate sulla planimetria (`world_x/world_y`) se la camera è calibrata
- camera, timestamp e confidenza

Il **re-identification tra camere è implicito**: la stessa persona ha lo stesso `person_id` su ogni camera grazie all'embedding ArcFace — non serve alcun algoritmo aggiuntivo di "ricucitura".

### 4.2 Calibrazione: due modalità

La proiezione da pixel del frame a coordinate della planimetria dipende da cosa inquadra la camera.

#### Modalità polare — *la camera NON vede il pavimento* (es. webcam su scrivania)

Senza pavimento inquadrato l'omografia non è applicabile. Si usa il metodo documentato in letteratura per la **stima monoculare della distanza dalla dimensione apparente del volto**: il viso umano adulto ha dimensioni fisiche quasi costanti, quindi per il modello pinhole:

```text
distanza   d = k / h_px                  (h_px = altezza del volto in pixel)
angolo     β = heading + s·(x_norm − ½)  (x_norm = posizione orizzontale nel frame)
posizione  P = C + d·(cos β, sin β)      (C = posizione della camera sulla mappa)
```

Le costanti (`heading` = orientamento camera, `s` ≈ FOV orizzontale, `k` = costante di distanza) vengono risolte **ai minimi quadrati** da ≥2 campioni di riferimento: l'utente si mette in un punto noto della stanza, clicca quel punto sulla mappa e preme "Cattura campione". I campioni devono trovarsi in zone orizzontali diverse dell'inquadratura (controllo di degenerazione).

#### Modalità omografia — *la camera vede il pavimento* (es. telecamera a soffitto)

Una matrice 3×3 stimata con `cv2.findHomography` da ≥4 coppie di punti **a terra** (pixel ↔ planimetria) mappa il piano del pavimento sulla mappa. Viene proiettato il centro-basso del bounding box.

### 4.3 Smoothing e precisione

- La dimensione del volto in pixel è rumorosa frame a frame → le posizioni sulla mappa sono filtrate con una **media mobile esponenziale** (α = 0.4, reset dopo 5 s senza avvistamenti)
- La precisione è **a livello di zona** ("vicino al letto / alla porta"), non centimetrica: il volto sta ~1.5 m sopra il piano modellato (omografia) e la dimensione del viso varia tra persone di ±10% (polare)

### 4.4 Visualizzazione

- **Vista Mappa** (dashboard): pallini live dei soggetti sulla planimetria, aggiornati ogni 2 s
- **Storico** (per persona): traiettoria su canvas per ogni camera, gradiente blu→verde dal punto più vecchio al più recente, intervallo da 15 minuti a 24 ore

---

## 5. Flusso Dati End-to-End

### 5.1 Riconoscimento in tempo reale

```text
[Webcam]
    │ frame BGR
    ▼
[CameraStream thread]
    │ frame BGR
    ▼
[FaceIdPipeline.process_frame()]
    │
    ├─[detect_and_encode(frame)]
    │     InsightFace: SCRFD detection → ArcFace embedding
    │     Output: [(top,right,bottom,left), embedding_512d]
    │
    ├─[recognizer.identify(embedding)]
    │     cosine_distance = 1 - (templates @ embedding)
    │     Output: (person_id, name, confidence)
    │
    ├─[repository.log_event()]          → DB (throttle 10 s)
    ├─[repository.log_position()]       → DB (1/s, con proiezione mappa + EMA)
    │
    └─ Output: [(location, person_id, name, confidence), ...]
         │
         ├─► broadcaster.push_frame(camera_id, annotated_frame)
         │       → JPEG encode SOLO se c'è un viewer collegato
         │
         └─► broadcaster.push_event(camera_id, name, confidence)
                 → queue dei subscriber SSE

[Browser — MJPEG]   GET /stream/0      → frame JPEG live
[Browser — SSE]     GET /api/events    → {"camera":"0","name":"Leo","confidence":0.91}
[Browser — Mappa]   GET /api/positions/map → [{"name":"Leo","world_x":...,"world_y":...}]
```

### 5.2 Iscrizione nuova persona (Web UI)

```text
[Browser] POST /api/enroll/start {"name": "Leo", "samples": 5}
    └─► _enroll_session = {name: "Leo", embeddings: [], required: 5}

[Browser] POST /api/enroll/capture (×5)
    └─► broadcaster.get_raw_frame("0") → frame ndarray
        detect_and_encode(frame) → embedding
        _enroll_session["embeddings"].append(embedding)

[Browser] POST /api/enroll/save
    └─► mean = np.mean(embeddings, axis=0)
        mean /= np.linalg.norm(mean)        ← rinormalizzazione L2 (essenziale!)
        repository.add_template(person, mean)
            → encrypt_embedding() → FaceTemplate → DB
        pipeline.force_reload() → riconoscimento attivo subito
```

### 5.3 Calibrazione polare di una camera

```text
[Browser /calibrate]
    1. clic sulla planimetria → posizione della camera (C)
    2. l'utente si mette in un punto noto della stanza
       clic di quel punto sulla mappa
       POST /api/calibration/0/sample → {x_norm, h_px} del volto live
    3. ripetuto per ≥2 punti in zone diverse dell'inquadratura
    4. POST /api/calibration/0 {mode:"polar", camera:C, samples:[...]}
       └─► solve_polar_calibration() → {heading, scale, k}  (minimi quadrati)
           pipeline.force_reload() → proiezione attiva subito
```

---

## 6. Sicurezza della Web UI

| Misura | Implementazione |
| --- | --- |
| **Basic Auth opzionale** | `WEB_PASSWORD` nel `.env`; confronto in tempo costante con `hmac.compare_digest` (previene timing attack) |
| **Default sicuro** | Il server ascolta solo su `127.0.0.1`; se esposto (`--host 0.0.0.0`) senza password viene loggato un warning esplicito |
| **Guard CSRF** | Le richieste mutanti (POST/PUT/PATCH/DELETE) con header `Sec-Fetch-Site: cross-site` vengono rifiutate (403) — l'header è impostato dal browser e non falsificabile da una pagina malevola |
| **Security headers** | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` |
| **Validazione input** | Nome persona: regex `[\w\s'.\-]`, max 100 caratteri; upload planimetria: max 10 MB, verificato come immagine decodificabile prima del salvataggio |
| **Chiave biometrica** | Errore esplicito all'avvio se `BIOMETRIC_SECRET_KEY` è vuota o è il placeholder |

---

## 7. Stack Tecnologico

| Componente | Tecnologia | Versione |
| --- | --- | --- |
| Face Detection | SCRFD (InsightFace) | buffalo_l |
| Face Recognition | ArcFace ResNet-100 | buffalo_l |
| Inference Runtime | ONNX Runtime | ≥1.18.0 |
| GPU Acceleration | CUDA | 12.x |
| Acquisizione Video | OpenCV | ≥4.8.0 |
| Geometria (omografia) | OpenCV `findHomography` | — |
| Web Framework | Flask | ≥3.0.0 |
| ORM | SQLAlchemy | ≥2.0.0 |
| Database | SQLite (locale) / PostgreSQL | — |
| Crittografia | cryptography (Fernet) | ≥41.0.0 |
| Configurazione | Pydantic Settings | ≥2.0.0 |
| Logging | Loguru | ≥0.7.0 |
| Runtime Python | Python | 3.10+ |

---

## 8. Conformità GDPR

I dati biometrici (embedding facciali) rientrano nella **categoria speciale** ai sensi dell'Art. 9 GDPR.

| Articolo GDPR | Requisito | Implementazione nel progetto |
| --- | --- | --- |
| Art. 5 — Minimizzazione | Solo dati strettamente necessari | Nessuna immagine salvata, solo vettori numerici cifrati |
| Art. 5 — Limitazione conservazione | Scadenza dati | `DATA_RETENTION_DAYS` + `run_retention()` automatico all'avvio |
| Art. 9 — Consenso esplicito | Per dati biometrici | `consent_given=True` prima di salvare qualsiasi template |
| Art. 17 — Diritto all'oblio | Cancellazione su richiesta | `DELETE /api/persons/{name}` + `delete_person.py` — elimina anche traiettorie (`CASCADE`) |
| Art. 25 — Privacy by design | Protezione by default | Embedding cifrati a riposo, server solo su localhost di default |
| Art. 32 — Sicurezza del trattamento | Misure tecniche | Fernet (AES-128-CBC + HMAC-SHA256), key derivation SHA-256, Basic Auth |

> **Nota sul tracking:** la registrazione della posizione nel tempo amplia il perimetro del trattamento rispetto al solo riconoscimento. Il consenso raccolto in fase di iscrizione deve coprire anche questa finalità; per deployment reali valutare una DPIA (Art. 35).

---

## 9. Configurazione e Deploy

### Variabili d'ambiente (`.env`)

| Variabile | Default | Descrizione |
| --- | --- | --- |
| `DATABASE_URL` | PostgreSQL locale | Stringa connessione — per SQLite: `sqlite:///./face_id.db` |
| `BIOMETRIC_SECRET_KEY` | — | **Obbligatoria.** Chiave per la cifratura degli embedding |
| `WEB_PASSWORD` | *(vuota)* | Basic Auth Web UI — obbligatoria se esposta oltre localhost |
| `CAMERA_SOURCES` | `0` | Indici/URL camere separati da virgola (es. `0,1` o `rtsp://...`) |
| `MATCH_THRESHOLD` | `0.5` | Soglia cosine distance (più basso = più severo) |
| `DET_THRESHOLD` | `0.5` | Confidenza minima del rilevatore SCRFD (più alto = meno falsi rilevamenti) |
| `MIN_FACE_PX` | `32` | Scarta volti più bassi di N px **del frame a piena risoluzione** (riflessi specchio, volti troppo lontani per essere identificati) |
| `DET_INPUT_WIDTH` / `DET_INPUT_HEIGHT` | `1280` / `736` | Canvas del rilevatore: **fissa la portata** (vedi §3.2). Lati multipli di 32 (arrotondati automaticamente), range 320–1920 |
| `USE_GPU` | `true` | Usa CUDA se disponibile |
| `POSITION_LOG_INTERVAL` | `1.0` | Secondi tra i punti di posizione salvati (per persona/camera) |
| `DATA_RETENTION_DAYS` | `365` | Giorni di conservazione dati biometrici |
| `DATA_DIR` | `data` | Base per artefatti persistenti (DB, validation, benchmark, log) — `/data` in Docker |
| `METRICS_ENABLED` | `true` | Strumentazione timing della pipeline (vedi §11) |
| `TELEGRAM_ENABLED` | `false` | Abilita gli alert Telegram (vedi §13) |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | — | Credenziali bot (da @BotFather / @userinfobot) |
| `UNKNOWN_ALERT_COOLDOWN` | `10.0` | Secondi minimi tra un alert sconosciuto e il successivo |
| `UNKNOWN_ALERT_MIN_DURATION` | `1.0` | Secondi di "sconosciuto" continuo prima di allertare |
| `UNKNOWN_ALERT_WARMUP` | `15.0` | Nessun alert nei primi N secondi (warm-up camera all'avvio) |
| `LOG_LEVEL` | `INFO` | Verbosità log (DEBUG/INFO/WARNING/ERROR) |

### Avvio

```bash
# Solo web UI (consigliato) — http://localhost:8000
python main.py --web

# Solo finestre OpenCV locali
python main.py

# Entrambe
python main.py --web --local

# Esposizione sulla LAN (richiede WEB_PASSWORD nel .env)
python main.py --web --host 0.0.0.0

# Iscrizione nuova persona da CLI
python scripts/enroll.py --name "Nome Cognome" --samples 5

# Cancellazione dati (GDPR Art. 17)
python scripts/delete_person.py --name "Nome Cognome"
```

---

## 10. Strumentazione delle Prestazioni

Strumentazione integrata per misurare FPS, latenza e uso risorse, visibile live nella dashboard. Disattivabile con `METRICS_ENABLED=false` (overhead trascurabile).

**`core/metrics.py`:**

- **`PerfTracker`** — finestra mobile (ultimi 60 frame) per camera: calcola FPS smussato e latenza media per stage. Thread-safe.
- **Provider risorse cross-platform** — sceglie il backend a runtime: **NVML** (`pynvml`) su x86+NVIDIA, **`tegrastats`** su Jetson (L4T), **`psutil`** come fallback. Restituisce GPU util/memoria/potenza/temperatura, CPU%, RAM; ogni campo degrada a `None` se non disponibile.

**Timing (`detector.py` + `pipeline.py`):** `detect_and_encode(timing=...)` separa il tempo di **detection** da quello di **embedding** (replicando `FaceAnalysis.get()`, con fallback difensivo). La pipeline misura detection/embedding/matching/end-to-end e il numero di volti per frame.

**Matcher ottimizzato (`recognizer.py`):** la matrice `(N×512)` dei template è precalcolata in `load()` e scambiata atomicamente — niente `np.stack` per frame. `benchmark_matching()` misura la latenza di `identify()` al variare della dimensione del DB (10…5000 template): resta sotto il millisecondo anche con migliaia di iscritti.

**Dashboard e API:**

- `GET /api/metrics` → JSON con FPS (per camera + aggregata), latenza per-stage e risorse.
- Pannello **Prestazioni** in `index.html`: card risorse, tabella per-camera, due grafici time-series (Chart.js) per FPS e latenza, polling 1s.
- **`scripts/benchmark.py`** (o `python main.py --benchmark`): carico controllato → report machine-readable in `data/benchmarks/<run_id>/` (`report.json` + `matching.csv`), etichettato con piattaforma e backend così gli stessi scenari sono confrontabili tra i target hardware (x86 CUDA, Jetson TX2, Orin).

---

## 11. Modalità di Validazione (esperimenti)

Strumento per **misurare l'accuratezza** del riconoscimento fornendo la ground truth: il sistema da solo non può sapere se un'identificazione è corretta. La verità a terra si stabilisce **dal vivo** (presentazione controllata: soggetto dichiarato per gli attraversamenti, mappa dei posti per la sessione comune) — modalità di **default, senza video** — oppure *a posteriori* rivedendo il filmato, se la registrazione video è esplicitamente attivata (fallback).

Il compito valutato è **identificazione open-set 1:N** (scenario watchlist / controllo accessi: una *galleria* di iscritti e dei *probe* che includono anche persone **non iscritte** che vanno rifiutate). Quindi le metriche primarie sono **FPIR** e **FNIR** (come in NIST FRVT/FRTE 1:N, valutazione di scenario ISO/IEC 19795), con curva DET ed EER — **non** metriche di verifica 1:1. FAR/FRR sono forniti solo come alias colloquiali. **Le metriche sono identiche** nelle due modalità: entrambe alimentano `detections.jsonl` + `labels.jsonl`.

> ⚠️ **Privacy:** di **default non viene salvata alcuna immagine** (`VALIDATION_RECORD_VIDEO=false`) → ripristino della postura «no images on disk». La registrazione del video annotato resta disponibile come **fallback opt-in** (toggle per-sessione o `.env`): in quel caso è l'unica funzione che salva immagini, deroga consapevole al design senza-immagini. Gli artefatti stanno sotto `data/validation/<id>/`, **fuori dal DB biometrico** e **mai versionati su git** (`data/` è in `.gitignore`). `scripts/clear_validation.py` li elimina dopo l'analisi. Dettagli e razionale: vedi **`validazione_senza_video_addendum.md`**.

**Registrazione (`core/validation.py` → `ValidationManager`):** una sessione nominata produce, per camera, il **video annotato** (`video/cam_<id>.mp4`) + **`detections.jsonl`** (un record per volto per frame: `timestamp_ms`, `raw_cosine_distance`, `best_match_person_id` e il **ranking completo dei candidati** `candidates`, così FPIR/FNIR/CMC sono ricalcolabili a qualsiasi soglia offline) + `session.json` (manifest con piattaforma auto-rilevata, galleria, soglia, camere). Allo start scrive anche **`PROTOCOL.md`**, un protocollo auto-documentante (tipo di test, schema dati, metriche, tassonomia verdetti). La pipeline registra ogni frame mentre la sessione è attiva (anche senza volti). Avvio/stop da UI o `python main.py --validation [NOME]`.

**Review UI (`/validation`):** layout split.

- **Sinistra — player a frame**: i frame JPEG sono estratti dall'mp4 on-demand (`/api/validation/<id>/frame/<cam>/<index>`) — evita il problema di codec (gli mp4 `mp4v` non sono riproducibili in `<video>`) e dà sync esatto col log. Navigazione con frecce/slider; ⏮⏭ saltano da un **evento** all'altro.
- **Destra — timeline eventi**: le detection sono raggruppate per **soggetto e tempo** (un evento = una comparsa continua), non JSON grezzo. Ogni riga mostra intervallo temporale, identità predetta, n frame, distanza media, identità vera e verdetto derivato.
- **Labeling per-evento**: l'operatore assegna la **identità vera** dell'evento (un iscritto della galleria, oppure *Non-mate*) — soglia-indipendente, così le metriche si ricalcolano a ogni soglia. Un click etichetta l'intero evento (bulk); tasti `1`–`9` = iscritti, `0` = Non-mate. Salvato in `labels.jsonl`. Il verdetto a soglia operativa è derivato per la visualizzazione.

**Tassonomia verdetti** (derivati da identità vera + distanze): `mate_correct` (Mate corretto, TP), `mate_miss` (Mate mancato → FNIR), `swap` (Scambio → FNIR, a parte), `false_positive` (Falso positivo → FPIR, critico), `non_mate_correct` (Non-mate corretto, TN).

**Metriche (`core/validation_metrics.py`):** unità di analisi = **evento/track** (i frame consecutivi dello stesso soggetto si aggregano per voto di maggioranza; il per-frame è riportato come secondario, con caveat di correlazione). Calcola:

- **FPIR** = eventi non-mate accettati / eventi non-mate; **FNIR** = eventi mate non identificati correttamente (miss + scambio) / eventi mate.
- **Curva DET** spazzando la soglia su tutte le `raw_cosine_distance` → `det_curve.csv`; **EER**; **FNIR a FPIR fisso** (1% e 0.3%, punti operativi di sicurezza).
- **Rank-1 e CMC** dai ranking dei candidati → `cmc.csv`.
- **Intervalli di confidenza Wilson** su FPIR/FNIR, **regola del 3** (limite ~3/N a zero errori) e **flag rule-of-30** di Doddington (<30 errori → stima imprecisa).
- **FAR/FRR** come alias etichettati. Breakdown **per-camera** con più camere. Export `metrics.json` + `det_curve.csv` + `cmc.csv`. Tutto riproducibile dai JSONL senza rieseguire le camere.

**Come migliora davvero la precisione:** la rete ArcFace è **pre-addestrata e congelata** (non si ri-addestra). Ma il risultato della validazione si applica al sistema: il bottone **"Applica soglia EER"** (`POST /api/settings/match_threshold`) imposta la `MATCH_THRESHOLD` ottimale **a caldo** sul recognizer e la **persiste nel `.env`**. La validazione serve anche a tarare `DET_THRESHOLD`/`MIN_FACE_PX` e a individuare iscrizioni deboli (da ri-fare).

**Layout dei file** prodotti per sessione:

```text
data/validation/<session_id>/
  PROTOCOL.md   session.json   detections.jsonl   labels.jsonl   runs.jsonl
  metrics.json  det_curve.csv  cmc.csv            video/cam_<id>_NNN.mp4   video/segments.json
```

I preset di condizione e il registro soggetti sono globali e riusabili: `data/validation_presets.json`, `data/validation_subjects.json`.

### 11.1 Setup esperimento (preset, soggetti, sessioni, run)

Per rendere le metriche *condition-aware* e la raccolta probe frictionless, la pagina `/validation` aggiunge un setup configurabile una volta e riusato:

- **Preset di condizione** (`core/validation_presets.py`): condizioni ambientali controllate di un attraversamento — posizione camera vs soggetto (frontale/laterale/angolata + angolo) e illuminazione (numero luci, disposizione, angolo) + note. CRUD da UI; i **parametri interi** vengono copiati nel `session.json` (record self-contained anche se il preset viene poi modificato).
- **Registro soggetti**: `S1…Sn` iscritti mappati a un `person_id` della galleria (mate); `U1…Un` sconosciuti **anonimi**, solo numero (non-mate — privacy). `subject_truth(label)` fornisce la verità a terra soglia-indipendente.
- **Tipi di sessione**: *attraversamento singolo-soggetto* (1 camera, 1 preset) e *sessione comune* (10 soggetti statici).
- **Run context + ground-truth automatica**: con `set_run_context(subject, preset)` (POST `/api/validation/run`) l'operatore dichiara chi sta attraversando e sotto quale condizione; ogni detection è taggata con `subject_label`/`preset_id` e — negli attraversamenti — riceve la **GT automatica** (S→mate `true_person_id`, U→`non_mate`): nessun labeling manuale. I cambi di run sono loggati in `runs.jsonl`. La **sessione comune** usa il labeling manuale esistente.
- **Wizard di avvio** (UI): destinazione → tipo+nome → soggetto (saltato per comune) → preset → conferma. Durante la registrazione un **summary live** mostra soggetto, condizione, destinazione, frame/segmenti e tempo, con cambio run a 2 tap.
- **Metriche per-condizione/per-soggetto**: `metrics.json` aggiunge `per_condition[preset_id]` e `per_subject[label]` (FPIR/FNIR/rank-1) per vedere come l'accuratezza varia tra le condizioni.

### 11.2 Disco esterno e filesystem

Gli artefatti (video, JSONL, CSV) possono andare su un **HDD/SSD esterno**: `VALIDATION_DIR` nel `.env` o il picker nel wizard (`core/storage.py`: rilevamento dischi via `psutil`, validazione scrivibilità/spazio/filesystem). **Vincoli gestiti:**

- Il **database SQLite resta sempre su storage interno** (ext4): FAT32/exFAT/NTFS hanno problemi di permessi/lock POSIX. Solo gli artefatti append-only vanno sull'esterno; l'app non monta dischi né installa driver (lavora con percorsi **già montati**).
- Il **video è registrato a segmenti** (`cam_<id>_NNN.mp4`, rotazione a ~3.5 GB o ~10 min) con indice `segments.json`: così il **limite 4 GB di FAT32** non viene mai raggiunto e la review scorre tra i segmenti (mapping frame-globale→segmento lato server).

**Montaggio host per piattaforma** (l'app usa il path già montato):

| FS | Linux/Jetson | Note |
| --- | --- | --- |
| **FAT32** (`vfat`) | nativo (`mount /dev/sdX1 /mnt/ext`) | limite 4 GB/file → gestito con i segmenti |
| **NTFS** | `ntfs-3g` (`apt install ntfs-3g`) | scritture sequenziali ok |
| **exFAT** | `exfat-fuse` + `exfatprogs` (`apt install exfat-fuse exfatprogs`) | su **Jetson TX2** (kernel vecchio) può servire il driver kernel exFAT abilitato / un rebuild; su JetPack recenti di norma ok |

**Docker:** il disco si monta **sull'host** e si fa **bind-mount** nel container (`-v /mnt/ext/faceid:/data/ext`), poi `VALIDATION_DIR=/data/ext`. L'app dentro il container scrive sul bind-mount; non gestisce mount/driver.

### 11.3 Modalità senza video (default) — ground truth dal vivo

La **modalità** è la **prima scelta del wizard** (step 1): *Mappatura (senza video)* o *Registrazione video (come prima)* — scelta esplicita obbligatoria che determina tutto il resto; il wizard è sequenziale (ogni step va completato prima del successivo). Di default `VALIDATION_RECORD_VIDEO=false`. In modalità mappatura una sessione **non registra video**: nessun byte di immagine tocca il disco, si scrivono solo i log testuali append-only. La verità a terra è stabilita **dal vivo**, per *presentazione controllata* (coerente con ISO/IEC 19795), in tre modi complementari:

- **Attraversamenti** — invariati: il soggetto dichiarato (`set_run_context`) dà la GT automatica per detection. Non serviva il video già prima.
- **Sessione comune — mappa dei posti** (`set_seating_map`, POST `/api/validation/seating`): l'operatore dichiara i posti occupati nell'ordine **sinistra→destra, fila per fila** → soggetto. A ogni frame le detection vengono **ordinate per posizione del bbox** (righe raggruppate per banda verticale con tolleranza ~0.6× l'altezza mediana del volto, poi sinistra→destra) e ciascuna riceve la GT del posto corrispondente, scritta in `detections.jsonl` come per gli attraversamenti. Deterministico, senza video, senza click. Se il numero di volti ≠ numero di posti, vengono etichettate solo le posizioni allineate (le eccedenze restano senza verità anziché essere assegnate male).
- **Correzione live click-to-assign** (`GET /api/validation/live/<cam>` + POST `/<id>/labels`): nel pannello live l'operatore clicca un volto sullo stream e assegna il soggetto; la label manuale finisce in `labels.jsonl` e **ha priorità** sulla GT automatica (a livello di frame). Il fotogramma è mostrato ma **mai salvato**. Per correzioni a livello di evento si usa il pannello di revisione (assegnazione bulk per evento), che funziona anche senza video.

`frame_index` è gestito da un **contatore per-camera del manager** (unica fonte di verità, con o senza video). Nel layout dei file, quando il video è spento la cartella `video/` non viene creata. La modalità è scelta da `record_video` in `POST /api/validation/start`; `session.json` registra `record_video` e `ground_truth_source`, e `PROTOCOL.md` si adatta di conseguenza.

> **Compromesso:** senza video **non c'è audit trail a posteriori** — non si può rivedere il filmato per contestare un'etichetta o ispezionare un errore. In contesti che richiedono quella verificabilità, attivare il video come fallback. Razionale completo: **`validazione_senza_video_addendum.md`**.

### 11.4 Profilo prestazioni (Standard vs Optimized-TX2) e confronto fasi

Una **singola immagine** espone due profili commutabili a runtime (`core/profile.py`, env `PERFORMANCE_PROFILE`, barra in alto nella dashboard + `POST /api/settings/profile`):

- **Standard** (Fase 1): comportamento **identico** all'attuale — `buffalo_l`, FP32/CUDA, risoluzione piena, nessun skip/tracker/batch.
- **Optimized-TX2** (Fase 2): FP16/**TensorRT** (engine costruito on-device, cache su `/data/engines`; INT8 opzionale), pack leggero `buffalo_s`, downsampling con remap dei bbox, frame-skip, **tracker IoU** (salta il re-embedding dei volti già identificati) e **batch embedding**. Ogni parametro è un `OPT_*` in `.env`.

Cambiare profilo ricostruisce l'analyzer InsightFace (nuovo pack/provider) **in background, senza riavvio e senza freeze** (`core/detector._rebuild_worker`): il vecchio analyzer continua a servire i frame finché il nuovo è pronto, poi swap atomico. Al cambio, la memoria nativa onnxruntime/TensorRT del vecchio analyzer viene **liberata** (`_dispose_analyzer` + `gc.collect()`) per non saturare gli 8 GB del TX2. Se su device la RAM non torna a baseline, `PROFILE_SWITCH_RESTART=true` fa ripartire il processo in modo pulito sul nuovo profilo (zero leak, ~secondi di gap feed). Il profilo attivo e i suoi parametri sono scritti in `session.json` (`profile`, `performance{…}`) e in `PROTOCOL.md`, e il **nome cartella** porta il suffisso `_standard` / `_optTX2`: sessioni delle due fasi restano separate e auto-descrittive su disco. Ogni run è una **cartella nuova** (`mkdir exist_ok=False`, suffisso `_2/_3…` su collisione) — niente è mai sovrascritto; se la destinazione esterna non è montata/scrivibile la sessione **non parte** (nessun fallback su eMMC).

> ⚠️ **Modello di riconoscimento per profilo (registrazione).** Standard usa `buffalo_l` (recogniser `w600k_r50`), Optimized di default `buffalo_s` (`w600k_mbf`): **spazi di embedding incompatibili**. I template volto sono perciò **taggati per modello** (`FaceTemplate.model_pack`) e il matching usa solo quelli del pack attivo → ogni profilo ha la **sua** registrazione (registra una volta per profilo; tornando a un profilo già registrato il riconoscimento funziona sempre). Per evitare la doppia registrazione: `OPT_MODEL_PACK=buffalo_l` nel `.env` → Optimized condivide il recogniser di Standard (embedding compatibili, una registrazione sola); resta comunque diverso per TensorRT fp16 + det downscale + frame-skip + tracker + batch (ma perde il confronto Fase-1/Fase-2 sul recogniser). **Migrazione obbligatoria** dopo l'aggiornamento su un DB già usato (template misti non taggati): `python scripts/wipe_templates.py` o `POST /api/persons/templates/wipe`, poi ri-registra.
>
> **Nota feed/risoluzione:** il video mostrato è sempre il **frame grezzo** della camera; `det_size` (Optimized 1280×720) imposta solo la risoluzione passata al **rilevatore**, non cambia il feed. Con tracker on l'identità è riportata tra frame (`embed_ms≈0`) senza ri-embedding. `pipeline._downsample` non fa mai upscaling (frame più piccolo di `det_size` → passa invariato).

**Confronto offline Fase 1 vs Fase 2** (nessuna camera): `core/compare.py` raggruppa le sessioni per profilo (opz. per preset), **ricalcola** FPIR/FNIR/EER/Rank-1 per gruppo dai JSONL salvati riusando `compute_session_metrics` (matematica invariata) ed emette il confronto + i delta in JSON/CSV. Da CLI `python scripts/compare_sessions.py [--by-preset] [--json out.json --csv out.csv]`, da web `GET /api/validation/compare` o il bottone **Confronta** in `/validation`.

> Deploy completo sul TX2 (immagine singola, disco esterno, profili): vedi il README §«Jetson TX2».

### 11.5 Wizard sessione, semaforo profilo e telemetria per-inferenza

**Semaforo profilo** (dashboard, config bar): pallino accanto ai bottoni Standard/Optimized-TX2 —
🔴 caricamento/switch in corso, 🟢 **verificato** (il pack/precisione REALMENTE caricati dal
build dell'analyzer coincidono col profilo richiesto; `GET /api/settings/profile/status`),
🟠 **mismatch** con la discrepanza mostrata (es. `.env` che punta entrambi i profili a buffalo_l —
incidente di laboratorio ora impossibile da non vedere). All'avvio `main.py` logga i valori
effettivi di `PERFORMANCE_PROFILE` e di tutti gli `OPT_*`.

**Wizard `/validation` (5 passi, sequenziale, back sempre attivo):** 1) preset a sinistra +
**destinazione disco obbligatoria** a destra (ultima scelta ricordata); 2) tipo **Singolo**
(attraversamenti, anche più utenti) / **Gruppo** + modalità mappatura/video; 3) **partecipanti dal
registro con nomi completi** ("S1 — Mario Rossi"), multi-selezione con spunte stabili +
"Sconosciuto"; 4) preset della sessione (default = ultimo usato); 5) riepilogo con **nome
auto-generato** `YYYYMMDD_HHMMSS_<Nomi>_<preset>_<profilo>_provaN` (N = contatore **globale** per
combinazione soggetti+preset+profilo, `trial_key`/`trial_n` in session.json) — l'operatore non
digita mai il nome → nome↔ground-truth non possono più divergere. Le sessioni finiscono
**automaticamente** nella cartella del giorno `validation/<YYYYMMDD>/` (niente più apri/chiudi
validazione); l'**Archivio** raggruppa per giorno (compat: layout flat e gruppi `val_*` legacy).

**Telemetria Tier A** (sempre attiva, overhead ~trascurabile, misurato dal benchmark): ogni record
di `detections.jsonl` porta `t_ms{pre,det,emb,match,total}`, `cycles`/`instructions` per
identificazione (perf_event via ctypes, `core/perfcounters.py`; se il kernel li nega —
`perf_event_paranoid`>2 nel container — servono `--cap-add PERFMON` o sysctl host, e il manifest
segna `perf_counters: unavailable`), `n_faces`, `det_input_wh`. A fine sessione `session.json`
aggiunge delta I/O disco (`/proc/self/io`), `mem_vmrss_kb` e latenza media/p95 delle append JSONL.

**Telemetria Tier B** (solo benchmark dedicati, MAI durante i test di accuratezza):
`scripts/benchmark_profili.py` (dentro il container) con `--preflight` (verifica dipendenze ARM
senza crash a metà run), stats mean/mediana/p95 per stadio, cicli/istruzioni mediani,
`--ort-profile` (profiler ONNX Runtime per-operatore su sessioni raw det+rec) e
`telemetry_overhead_pct`; `scripts/run_benchmark.sh` (host) cattura tegrastats a 5 Hz con **EMC%**
(memory controller — su TX2 CPU+GPU condividono la banda LPDDR4: EMC saturo a GPU scarica = collo
di bottiglia di memoria); `scripts/generate_report.py` produce `performance_report.md` con la
sezione intrusività. Opzionale host-side: `trtexec --loadEngine=... --dumpProfile` per i per-layer
TensorRT.

### 11.6 Fix operativi post-deploy TX2

- **Bootstrap dischi:** `deploy-jetson.sh` e l'avvio dell'app creano `models/engines/validation`
  sotto `EXT_DISK`/`DATA_DIR` (SD vuota → il symlink `~/.insightface` non pende più); `/data` non
  scrivibile = **errore fatale esplicito**, mai fallback su eMMC.
- **Healthcheck:** `GET /healthz` è l'unico endpoint **esente da autenticazione** (liveness Docker;
  nessun dato sensibile). Il HEALTHCHECK dell'immagine punta lì (prima colpiva un endpoint
  auth-gated → 401 → container `unhealthy` permanente).
- **Etichetta piattaforma:** `platform` nel manifest = modello board da device-tree + suffisso dai
  provider REALI della sessione (`jetson-tx2-trt`/`-gpu`/`-cpu`; stessa fonte del semaforo);
  refresh allo stop della sessione. Mai più `arm64-cpu` fasullo.
- **perf_event nel container:** il seccomp di default di Docker consente `perf_event_open` solo
  con CAP_SYS_ADMIN (e il kernel 4.9 di L4T r32 non ha CAP_PERFMON). Il compose usa
  `security_opt: seccomp:./docker/seccomp-perf.json` = profilo default moby + quella sola syscall.
  `seccomp:unconfined` va usato SOLO come fallback diagnostico. I log di `core/perfcounters.py`
  distinguono paranoid host vs seccomp.
- **Filtro dischi:** `/api/storage/drives` legge `/proc/mounts` e mostra solo partizioni reali
  (device `/dev/*`, fstype ext/vfat/exfat/ntfs/…, dedup per device col mountpoint più corto,
  test di scrittura reale) — niente più bind-mount del container tipo `/etc/hosts`.
- **Destinazione obbligatoria lato server:** `POST /api/validation/start` risponde **400** senza
  destinazione (request o `VALIDATION_DIR`) e **ri-valida** la destinazione allo start
  (esistente+scrivibile) — l'obbligo non è più solo nel wizard.

### 11.7 Telemetria hardware per-embedding (sysfs in-process)

Durante QUALSIASI validazione il software registra DA SOLO — senza tegrastats, script o
orchestratori — lo stato hardware per ogni embedding, letto in-process da **sysfs** (tegrastats è
solo un frontend su quei file) e salvato nei normali JSON di sessione sulla SD. Modulo
`core/jetson_sysfs.py` (zero dipendenze, py3.6): auto-discovery dei nodi al primo campione, cache
TTL **20 ms** (a 30 fps ~1 lettura reale/frame), costo del campione misurato e loggato una volta,
degradazione elegante su x86/nodi assenti. I nodi sono bind-montati **read-only** nel container
(vedi `docker-compose.jetson.yml`); nessun `--privileged`.

**Canali e sorgenti sysfs (TX2 / L4T r32.7):**

| campo | unità | sorgente sysfs |
| --- | --- | --- |
| `gpu_load_pct` | % | `/sys/devices/gpu.0/load` (0–1000 ‰, /10) |
| `power_mw{rail}` | mW | INA3221: `ina3221x/*/iio:device*/rail_name_N`+`in_powerN_input` (fallback hwmon `ina3221`) |
| `temp_c{zona}` | °C | `/sys/class/thermal/thermal_zone*/{type,temp}` (m°C /1000) |
| `freq_mhz{cpuN,gpu,emc}` | MHz | `cpu*/cpufreq/scaling_cur_freq` (kHz), devfreq `*gp10b*`/`*emc*/cur_freq` (Hz) |
| `emc_util_pct` | % | freq EMC / EMC max (o `/sys/kernel/actmon_avg_activity/mc_all`) |
| `throttling` | bool | best-effort: qualche CPU cur_freq < 0.9·max_freq |

**Dove finiscono i dati:**
- **Per-embedding** in `detections.jsonl` → chiave `hw{}` accanto a `t_ms{}`+`cycles`/`instructions`
  (tutti i rail INA scoperti, sincronizzati al frame).
- **Aggregati** in `session.json`: `hw_aggregate{canale:{mean,median,p95,peak}}` per ogni canale
  numerico; `energy_per_id{total_uj,mean_uj,n}` = energia per identificazione (∫VDD_IN sul tempo di
  embed; mW·ms = µJ); `telemetry_sampling_cost_us` (overhead del sampling); `throttling_frac`
  (frazione di frame in throttling); `destination_device` (disco SD/USB/eMMC scritto).

Il pannello live `/api/metrics` espone anche `sysfs{}` quando disponibile. Su board diverse dal TX2
i canali assenti vengono semplicemente omessi (log una-tantum).

### 11.8 Persistenza runtime, telemetria robusta e layout validazione

- **Boot disaccoppiato dai file scritti a runtime:** la UI persiste i cambi (profilo, soglia) in
  `${DATA_DIR}/runtime.env` sul disco esterno (non più `/app/.env`). `config.settings` lo carica in
  `os.environ` all'avvio in modo **best-effort**: se manca `python-dotenv` o il file, l'app parte
  comunque dalle env del compose. `python-dotenv==0.20.0` è ora in `requirements-jetson.txt`
  (pydantic v1 lo richiede per leggere `.env`): la sua assenza causava un crash-loop
  `ModuleNotFoundError: dotenv` a ogni restart dopo uno switch profilo.
- **Costo telemetria:** TTL cache sysfs default **100 ms** (`SYSFS_TTL_MS` per override); a 30 fps
  le letture I2C reali dei rail INA scendono a ~10/s. `telemetry_sampling_cost_us` in `session.json`
  è ora la **mediana a regime** (esclusa la prima lettura a freddo), non più la chiamata cold.
- **Energia con tracker:** con un volto persistente il tracker salta il re-embed (`emb_ms=0`) →
  nessun campione per-identificazione. `energy_per_id` lo dichiara esplicitamente
  (`{"n":0,"note":"no re-embed (tracker hit)"}` vs `{"note":"misura non disponibile"}`) e c'è sempre
  `energy_per_frame` (∫VDD_IN su tutti i frame processati).
- **Etichetta piattaforma:** `docker-compose.jetson.yml` monta `/proc/device-tree/model:ro` →
  `detect_platform_label()` produce `jetson-tx2-trt` (non più `arm64-trt`). Se il nodo resta
  illeggibile, log del motivo + fallback all'arch.
- **EMC:** su questa build L4T non esiste un `devfreq` EMC → `emc_util_pct`/`freq_mhz.emc` sono
  **omessi** (degradazione elegante). Il sampler prova anche `devfreq`, poi debugfs
  (`/sys/kernel/debug/clk/emc/clk_rate`) e `actmon`; se nessuno è montato, il campo resta assente
  senza errori.
- **Switch profilo rapidi:** un token di epoch impedisce a un warm-up del profilo precedente, che
  termina in ritardo, di sovrascrivere l'analyzer del profilo nuovo (build obsoleta scartata).

**Layout `/validation` (riorganizzato):**
- **⚙ Configurazione esperimento** (in alto, sempre): SOLO **preset di condizione** (sx) +
  **memoria di destinazione obbligatoria** (dx). Il registro soggetti NON è più qui. In coda, un
  toggle **Revisione verità a terra** chiuso di default (etichettatura a posteriori dei video —
  separata dal flusso, non parte per sbaglio).
- **▶ Nuova sessione** (4 step): 1) **tipo** Singola/Gruppo (obbligatorio) + **modalità**
  mappatura/video; 2) **registro soggetti CRUD inline** (compare dopo il tipo): iscritti S→persona
  col **nome completo sempre visibile**, sconosciuti U, `Salva registro` — i soggetti salvati sono i
  partecipanti; 3) **preset** (default ultimo usato); 4) **riepilogo + nome auto-generato**
  `YYYYMMDD_HHMMSS_<NomiCompleti>_<preset>_<profilo>_provaN` con profilo/semaforo; `● Avvia`
  (bloccato senza destinazione validata o senza partecipanti). Back a ogni step; dopo lo stop
  riparte dallo step 1. Cartella giornaliera `validation/<YYYYMMDD>/` invariata.

### 11.9 Isolamento embedding per-modello + tag _L/_S in UI

Gli embedding dei due modelli vivono in spazi 512-d **incompatibili** (buffalo_l = w600k_r50,
buffalo_s = w600k_mbf) e non devono MAI mischiarsi.

- **Isolamento (backend, già attivo + rafforzato):** ogni `FaceTemplate` è taggato con
  `model_pack = profilo attivo` alla registrazione (`add_template`, ora con assert che il pack sia
  determinato). Il riconoscimento carica SOLO i template del pack attivo
  (`load_all_templates(pack, require_pack=True)`): un pack mancante **solleva** invece di caricare un
  mix. Le righe legacy con `model_pack` NULL non matchano mai e sono segnalate allo startup
  (`count_untagged` → WARNING). Al reload dei template il log mostra
  "Riconoscimento isolato sul modello '&lt;pack&gt;': N template". `/api/persons/templates/wipe` per
  ripulire un DB legacy.
- **Tag _L/_S (UI, solo visuale):** accanto a ogni nome compare il modello dell'embedding —
  `_L` (buffalo_l) / `_S` (buffalo_s). Regola: utente registrato su **entrambi** i modelli → si
  mostra il **modello attivo**; su uno solo → quello. `/api/persons` restituisce `packs`, `suffix`,
  `active_pack`, `active_letter`. Il tag compare in: lista persone e rilevamenti recenti della
  dashboard, overlay camera (`annotate_frame`), registro/riepilogo/menu della validazione. È
  **display-only**: i payload inviano `person_id` e i nomi salvati (nome-sessione, ground-truth,
  `detections.jsonl`, metriche) restano puliti, senza suffisso.

### 11.10 Distanza live (optimized), rallentamento allo switch, cattura continua

- **Distanza/confidenza che si aggiorna in profilo optimized:** il tracker IoU cacha l'embedding di
  un volto per saltare il forward ArcFace; senza un re-embed periodico il match gira sullo stesso
  embedding e la % a video resta **congelata**. `OPT_REEMBED_EVERY` (default 10) forza il re-embed
  di un volto tracciato ogni N frame processati → la distanza si aggiorna ~1-2×/s mantenendo gran
  parte del risparmio del tracker. 0 = comportamento vecchio (distanza statica). Standard re-embedda
  sempre (non usa il tracker).
- **Rallentamento del video al cambio profilo (NORMALE, non un bug):** allo switch il nuovo profilo
  ricostruisce l'analyzer / gli engine TensorRT in **background** mentre il vecchio continua a
  servire i frame → contesa CPU/GPU sulla TX2 → calo temporaneo di FPS del live. Si normalizza a
  build completata; dalla 2ª volta è quasi istantaneo grazie alla cache degli engine
  (`/data/engines`). Nessuna azione richiesta.
- **Registrazione volto a cattura continua:** la registrazione non ha più il limite di 5 scatti
  manuali. Si preme **● Avvia cattura** e il client acquisisce ~5 frame/s (finché non si preme
  **■ Stop e salva**); i frame senza volto o con più volti vengono saltati senza interrompere il
  loop; l'embedding salvato è la **media di TUTTI** i campioni raccolti (più frame → embedding più
  robusto, come il riconoscimento autonomo). Cap di sicurezza a 300 campioni. Endpoint invariati
  (`/api/enroll/start|capture|save|cancel`); `start` accetta `continuous:true` (modalità manuale
  legacy ancora supportata).

### 11.11 Validazioni (campagne): contenitore d'esperimento e provaN

Una **validazione (campagna)** è il contenitore dell'esperimento:
`validation/<YYYYMMDD>_<nome>/` con `campaign.json`
(`campaign_id`, `name`, `created_at`, `closed_at`, `notes`, `is_test`, `auto`) e dentro le sessioni
(struttura di sessione **invariata**: cambia solo il genitore).

- **provaN è relativo alla campagna:** `count_trials(trial_key, scope=<campagna>)` conta solo
  dentro il contenitore attivo → in una validazione nuova la prima sessione di una combinazione
  (soggetti+preset+profilo) è sempre `prova1`. Prima il contatore era globale sull'intero albero e
  arrivava a `prova7` anche per esperimenti slegati.
- **Apertura/chiusura:** barra "🧪 Validazione attiva" sopra il wizard — `▶ Nuova validazione`
  (nome + flag "di prova") e `■ Chiudi validazione`. Aprire una nuova con una già attiva è
  **bloccato** (409): si chiude prima, esplicitamente. **Aprire/chiudere non tocca la
  configurazione**: preset, destinazione validata e profilo restano invariati (cambia solo il
  contenitore e il contatore).
- **Nessuna sessione sciolta:** se non c'è una campagna aperta, la prima sessione ne crea una
  **automatica di giornata** (`<YYYYMMDD>_giornata`, `auto:true`) — nessun blocco per l'operatore.
- **Persistenza:** la campagna attiva è un marker `validation/.active_campaign.json`, letto
  **on-demand** (mai al boot → nessun rischio dotenv) e residente sul disco dati, quindi sopravvive
  a `docker restart` e segue il disco. Un marker che punta a una cartella rimossa = "nessuna
  attiva" (nessun crash).
- **API:** `GET /api/validation/campaign/active`, `GET /api/validation/campaigns`,
  `POST /api/validation/campaign/start|close`, `DELETE /api/validation/campaign/<folder>`
  (solo `is_test`, altrimenti 403).
- **Retro-compatibilità:** `scan_sessions` riconosce campagne (`campaign.json`), vecchi gruppi
  manuali (`validation.json`), cartelle giornaliere e sessioni flat; l'archivio le raggruppa tutte
  (le legacy sotto "(senza campagna)") e il Confronto fasi continua a funzionare. Nessuna
  migrazione dei dati esistenti.
- **Registro soggetti auto-save:** ogni modifica persiste da sola (debounce ~600 ms) — niente più
  stato "non salvato" ambiguo; l'indicatore mostra "salvataggio…/✓ salvato".
- **Galleria per modello attivo:** `/api/persons` espone `for_active_pack`; dashboard e menu del
  registro mostrano **solo** chi ha un embedding per il pack attivo (gli altri sono elencati a
  parte come "registrati su un altro modello"), così dopo uno switch non resta nessun residuo
  fantasma del modello precedente.

---

### 11.12 Portata a distanza: misure sul campo (28-29/07/2026)

Prove sulla camera del laboratorio (Axis 1080p, montata in alto, inquadra l'intera stanza —
`cam3`), soggetto singolo, stessa camminata ripetuta: **15 s a 3 m → indietro lentamente fino in
fondo alla sala → 15 s lì → avanti fino a 2 m → 15 s lì**. Ground truth dai `position_logs`
(altezza bbox in px del frame originale) e dallo stream eventi.

**Il difetto che ha originato le prove.** Il canvas del rilevatore era fisso a 640×640 (vedi
§3.2): oltre i ~3 m nessun volto veniva rilevato, con **entrambi** i profili. Le 17 sessioni di
validazione registrate fino ad allora erano tutte primi piani (bbox 225–490 px), quindi il
problema non poteva emergere prima.

**Quanto è grande un volto in questa sala** (misurato, non stimato):

| Posizione | altezza bbox |
| --- | --- |
| 2 m | 140–158 px |
| 3 m | 79–86 px |
| fondo sala | **34–41 px** |

Con la vecchia configurazione, **il 46 % dei campioni di una camminata stava sotto
`MIN_FACE_PX=80`** e i più lontani erano sotto il pavimento di rilevabilità del canvas 640×640:
invisibili, non "scartati".

**Confronto dei due modelli a parità di `det_input` 1600×896:**

| | buffalo_l (standard, FP32/CUDA) | buffalo_s (optimized, TRT-FP16) |
| --- | --- | --- |
| 3 m (volto ~83 px) | conf **0.79** | conf **0.70** |
| fondo sala (34–41 px) | **identificato in continuità**, conf 0.51–0.59 | **rilevato ma NON identificato** — 38 s di "Sconosciuto" |
| 2 m (~145 px) | conf 0.78 | conf 0.80 |
| costo | **3,6 fps**, detect_ms 280 ms | **16,8 fps**, detect_ms 50 ms |

Durante i 38 s di buco, `perf.cameras.cam3.faces` è rimasto **1.00**: il volto era rilevato, ma
la distanza coseno non è mai scesa sotto `MATCH_THRESHOLD`. Il riaggancio è avvenuto a ~52 px.

**Conclusione operativa — due grandezze distinte, da non confondere:**

- **portata di RILEVAMENTO** → la governa `DET_INPUT_WIDTH/HEIGHT`. Risolta: a 1600×896 un volto
  di 34 px viene visto.
- **portata di IDENTIFICAZIONE** → la governa il **modello** (e i template). Misurata:
  **buffalo_l fino a ~34 px, buffalo_s fino a ~47–52 px.**

**Alzare `det_input` NON alza la confidence.** A parità di dimensione del volto (~83 px) buffalo_s
dà ~0.70 sia a 1280×736 sia a 1600×896: il crop che va ad ArcFace contiene gli stessi pixel reali:
un canvas più grande serve a *trovare* il volto, non a *descriverlo* meglio. Per guadagnare
confidence a distanza le leve sono il modello (buffalo_l) o un **template iscritto a distanza**,
così la galleria contiene un embedding alla scala reale d'uso.

**`OPT_DET` è un tetto nascosto.** Nel profilo optimized il pre-downsample avviene *prima* del
rilevatore: alzare `DET_INPUT_*` senza alzare `OPT_DET_WIDTH/HEIGHT` non produce alcun effetto
(SCRFD si ritroverebbe a ingrandire un frame già ridotto). Un warning nei log lo intercetta.
A differenza dei tre parametri di §3.2, **`OPT_DET_*` non è tarabile a caldo**: vive solo in
`runtime.env` e richiede un riavvio.

**Persistenza verificata su tre riavvii consecutivi:** `PERFORMANCE_PROFILE`, `DET_INPUT_WIDTH/
HEIGHT`, `MIN_FACE_PX`, `DET_THRESHOLD`, `OPT_DET_WIDTH/HEIGHT` tornano da `${DATA_DIR}/runtime.env`
senza interventi. Nota: dopo un cambio di `det_input` sul profilo optimized, TensorRT ricostruisce
il motore per la nuova forma ai primi frame (~1,5 min, poi in cache).

### 11.13 Revisione offline: archivio, esclusione sessioni, player H.264, export

A esperimento concluso i dati si copiano 1:1 dal device a una workstation e si rivedono lì. La
copia **non viene mai modificata**: esclusioni, verdetti e note finiscono in file **nuovi**.

- **Sorgente dati (barra in cima a `/validation`)**: campo per la root della copia + *Valida e usa*
  → "✓ cartella valida: N campagne · M sessioni". La scelta è persistita in
  `~/.config/faceid-review.json` (letto **on-demand**, mai al boot). La root di revisione è
  indipendente da quella di registrazione.
- **Modalità archivio (sola lettura)**: automatica quando la root di revisione non è quella di
  registrazione **oppure** non ci sono camere connesse; override manuale (`automatico/ON/OFF`).
  Badge **"ARCHIVIO — sola lettura"**; avvio sessione, enroll, cambio profilo e gestione campagne
  rispondono **409**, mentre revisione, etichettatura, metriche, confronto ed export restano attivi.
- **Campagna in revisione**: elenco di tutte le campagne della root (nome, sessioni, escluse,
  profili), **ordinate per data discendente con la più recente preselezionata**. Una campagna può
  essere marcata **esclusa** (resta su disco, sparisce da metriche/export).
- **Esclusione sessioni** (il punto centrale): tabella con nome sessione (che **contiene la GT
  dichiarata**), profilo, tipo, n. detection, n. label e stato (da rivedere / rivista / esclusa);
  filtri rapidi; **selezione multipla** + *Escludi/Includi selezionate* con motivo. Lo stato vive in
  `review_state.json` **accanto a `campaign.json`** (scrittura atomica, merge per chiave):
  `{sessions: {<id>: {excluded, reason, reviewed, verdict, notes, updated_at}}}`. `session.json`,
  `detections.jsonl` e i video restano byte-identici.
- **Player H.264**: i video registrati usano `mp4v`, che **i browser non decodificano**. Il server
  ne produce una versione H.264 **on-demand** (`ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags
  +faststart`) in cache sotto `~/.cache/faceid-review/` — mai dentro la copia — servita con
  **HTTP Range** (seeking reale). Bottone **Pre-transcodifica** per convertire l'intera campagna in
  background. Senza ffmpeg: messaggio esplicito e fallback ai frame JPEG decodificati lato server.
  Le registrazioni **nuove** provano `avc1` e ricadono su `mp4v` se l'encoder manca (verifica
  `isOpened()`, log esplicito).
- **Revisione a tre riquadri**: video (i riquadri con nome/confidenza sono già disegnati) ·
  **GT dichiarata** (nome sessione + soggetti, soglia, pack, profilo, mappa posti) · **rilevato dal
  software** (timeline eventi con identità, distanza coseno, candidati). Sync bidirezionale
  tabella↔video via `frame_index`, velocità 0.5×/1×/2×, frame-by-frame. Scorciatoie: `C` GT
  corretta, `X` mismatch (+ chi c'era davvero), `E` escludi sessione, `↑/↓` sessione
  precedente/successiva, `←/→` frame, `Spazio` play. In UI è esplicito che **si conferma chi c'era
  davvero, non se il modello ha indovinato**.
- **"✅ Concludi validazione"** → `export/<campagna>_<timestamp>/` dentro la root dati, sulle sole
  sessioni **incluse**: `metrics_<profilo>.json`, `det_<profilo>.csv`, `cmc_<profilo>.csv`,
  `comparison.json|csv`, `telemetry.json`, `review_state.json`, `MANIFEST.json` (root, campagna,
  commit git, incluse/escluse con motivo) e **`REPORT.md`** con le tabelle pronte per il paper:
  ogni percentuale con **denominatore e IC di Wilson 95%**, delta Optimized−Standard e la sezione
  **limiti dichiarati** (regola del 30, regola del 3, galleria piccola). Export riproducibile:
  stesso input → stesso output.

**Avvio della revisione offline sulla workstation:**

```bash
cd ~/Face-recognition-Computer-Vision
python main.py --web --host 127.0.0.1        # nessuna camera necessaria
# http://127.0.0.1:8000/validation → barra "Sorgente dati" → percorso della copia → Valida e usa
```

### 11.14 Semantica delle azioni, recupero della selezione, modale e sezioni per profilo

**Le tre azioni di massa** (una per sezione di profilo, mai cross-profilo):

| Azione | Scrive | Effetto |
| --- | --- | --- |
| 🚫 **Escludi selezionate** | `excluded:true` + `reason` + `reviewed:true` | fuori da metriche ed export |
| ✓ **Conferma selezionate come valide** | `excluded:false` + **`reviewed:true`** | resta inclusa, sparisce da "da rivedere" |
| ↺ **Annulla revisione** | `excluded:false` + `reviewed:false` | torna neutra (per correggere un errore) |

> La vecchia coppia "Includi/Escludi" è stata rimossa: "Includi" inviava solo `excluded:false` —
> **già il default** — e non scriveva `reviewed`, quindi era un **no-op**: le ripetizioni sbagliate
> restavano incluse e tutto tornava a "⚠ da rivedere". È il bug che ha fatto perdere due ore di
> curatura. Ogni azione ora risponde con l'esito esplicito e con il contatore prima→dopo.

**Contatori sempre visibili**, per sezione e totali: *N da rivedere / M confermate / K escluse*.
Se un'azione non cambia i numeri, si vede subito.

**Recupero della selezione precedente** (`↩ Recupera selezione precedente`): `update_sessions()`
crea un record per **ogni** sessione toccata, quindi la presenza di una chiave in
`review_state.json` è l'elenco delle sessioni selezionate in una revisione passata. Il recupero lo
riconverte in stato reale:

- `GET /api/review/<campagna>/recovery` → **anteprima obbligatoria**: per profilo, le toccate
  (→ confermate) e le mai toccate (→ da escludere), con i conteggi e i **timestamp dei click**
  (utili per capire se fu una curatura o un "seleziona tutto").
- `POST .../recovery` con `{"confirm": true}` → **backup datato** `review_state.<ts>.bak.json`
  accanto all'originale, poi toccate → `reviewed:true`, mai toccate → `excluded:true` +
  `reason:"ripetizione non selezionata in revisione"` + `reviewed:true`.
- **Due guardie** (409, senza scrivere nulla né creare backup): *tutte* toccate → lo stato non
  discrimina; *nessuna* toccata → escluderebbe tutto. Rieseguirlo non peggiora lo stato.

**Revisione in modale**: cliccare una sessione apre il pannello in un **overlay sopra la lista**
(il nodo viene spostato, non ricreato: stato e video intatti). Niente `scrollIntoView`, quindi la
**posizione nella lista e le checkbox restano dove sono**. Chiusura con **Esc** o clic fuori;
`← prec` / `succ →` (e `↑`/`↓`) navigano **solo dentro lo stesso profilo**; aprire un'altra sessione
a modale aperta ne cambia solo il contenuto.

**Sezioni per profilo**: la lista è divisa in **STANDARD** e poi **OPTIMIZED-TX2** (l'esperimento è
stato fatto prima con un modello e poi con l'altro), ciascuna collassabile, con conteggi,
"seleziona tutto" e azioni di massa **proprie**. Il profilo viene dal manifest `session.json`, con
fallback sul suffisso `_optTX2`/`_standard` del nome cartella. Il filtro a tendina resta come
filtro aggiuntivo.

### 11.15 Due livelli di lettura: FRAME e EVENTO

Il pannello di revisione mostra **due livelli distinti**, ed è essenziale non confonderli:

- **FRAME CORRENTE** — la detection del **singolo fotogramma** visualizzato: identità predetta,
  `raw_cosine_distance`, **accettato/respinto** rispetto alla soglia di sessione, `face_id` (tutti
  i volti, se il frame ne ha più d'uno). Cambia a ogni frame. Se per quel `frame_index` non esiste
  alcuna riga in `detections.jsonl` il pannello dice **"nessun volto rilevato in questo frame"**:
  è un fallimento del *detector*, diverso da un volto **respinto** dal *matcher* (che compare come
  "Sconosciuto").
- **EVENTO (aggregato della traccia)** — predizione **a maggioranza**, distanza media, verdetto e
  range frame. **È questo il valore che entra nelle metriche**, e per definizione **non cambia**
  scorrendo i frame dentro la stessa traccia. Accanto c'è il **breakdown** `N corretti / M swap /
  K mancati su T frame`, che rende evidente perché il verdetto è quello.

**Perché l'unità di analisi è l'evento e non il frame.** I frame consecutivi di una stessa traccia
sono osservazioni **correlate**: contarli come indipendenti sarebbe pseudo-replicazione e
gonfierebbe artificialmente la numerosità campionaria. L'evento (un attraversamento) è l'unità
primaria secondo ISO/IEC 19795 e NIST FRVT; backend (`_mate_decision` in
`core/validation_metrics.py`) e UI (`derivedVerdict`) usano la **stessa** regola di maggioranza.
Esempio reale: su posa **laterale-90** una sessione con 2 riconoscimenti su 16 frame produce
legittimamente `mate_miss`, pur avendo qualche frame corretto — ed è esattamente il risultato
scientifico atteso (sensibilità alla posa), non un errore di calcolo.

**Seek frame-accurate.** Il player deve mostrare *esattamente* il fotogramma descritto dal
pannello. Tre difese:

1. la transcodifica H.264 usa **`-g 1`** (ogni fotogramma è keyframe): con il GOP di default una
   clip breve aveva **un solo keyframe**, e il seek del browser non era garantito esatto. Costa
   ~2,5× in dimensione su una cache rigenerabile (`~/.cache/faceid-review/`), e la chiave di cache
   include la **versione di codifica**, così un cambio di parametri rigenera i file vecchi;
2. la ricerca punta al **centro** del fotogramma — `t = (pos + 0.5)/FPS` — invece del bordo
   `pos/FPS`, che in virgola mobile può cadere nel fotogramma precedente (off-by-one silenzioso);
3. accanto al frame richiesto viene mostrato il **fotogramma effettivamente letto**
   (`frame 7 · letto 7 ✓`, oppure `⚠ letto 6`): uno scarto resta visibile invece che silenzioso.

La conversione `frame_index` globale ↔ posizione nel video applica l'offset `first_frame` del
segmento servito (esposto da `/api/review/video/<sid>/<cam>/status`).

### 11.16 Due modi di visualizzazione: teatro e schermo intero

Nella modale il player sta in una colonna su due: per giudicare *chi c'era davvero* in un
fotogramma spesso serve vederlo grande. Due modi, nella barra dei controlli e da tastiera:

- **▭ Teatro** (`T`) — la card perde il limite di larghezza, la griglia passa a una colonna sola
  (video sopra, timeline degli eventi sotto) e il video arriva a `78vh`. Resta **dentro la pagina**:
  si continua a scorrere, si vedono i grafici. Lo stato è ricordato in `localStorage`
  (`faceid_theater`), così passando da una sessione all'altra non va riattivato.
- **⛶ Schermo intero** (`F`) — Fullscreen API su **`#review-stage`**, non sul `<video>`: in
  schermo intero restano quindi visibili **video, barra dei controlli, slider dei frame, FRAME
  CORRENTE, EVENTO e i tasti di verdetto C/X/E**. Andando in fullscreen sul solo elemento video si
  sarebbero persi tutti i controlli custom (il browser avrebbe mostrato i suoi).

Niente librerie: tre `id` aggiunti al markup esistente (`review-modal-card`, `review-grid`,
`review-stage`), regole CSS su `body.theater` e `:fullscreen` (+ `:-webkit-full-screen`), e
`max-height` con `object-fit: contain` in tutti gli stati perché il video non sfondi mai il
contenitore. **Transcodifica, cache e seek frame-accurate non cambiano**: è lo stesso `<video>`.

**Le due trappole, chiuse.** (1) Spostare un nodo DOM mentre è in fullscreen annulla il fullscreen:
`showReviewModal()` sposta il pannello **solo** quando la modale è chiusa, quindi passare alla
sessione precedente/successiva ne cambia solo il contenuto e lo schermo intero **sopravvive**;
`closeReviewModal()` esce dal fullscreen **prima** di rimettere il nodo al suo posto. (2) `Esc` in
fullscreen deve solo uscire dal fullscreen — se chiudesse anche la modale si perderebbe la sessione
aperta con un tasto solo: la guardia nel `keydown` ignora `Esc` finché `document.fullscreenElement`
è attivo, un secondo `Esc` chiude la modale.

**Non-regressione verificata sull'archivio reale**: export rigenerato e confrontato byte-a-byte con
il precedente — `comparison.json|csv`, `metrics_*.json`, `det_*.csv`, `cmc_*.csv` **identici** (8/8);
`review_state.json` invariato (stesso SHA-1) dopo lo stop e il riavvio dell'app, con i 36 verdetti e
le 8 esclusioni al loro posto. Nessun file Python toccato.

### 11.17 Sessioni di gruppo: `face_id` non è una persona, tracce ricostruite, collisioni di identità

Durante la revisione di una **sessione di gruppo frontale** (gemelli omozigoti affiancati, uno
iscritto e uno no) il sistema assegna la **stessa identità a due volti distinti nello stesso
fotogramma**, senza alcun segnale di errore. Per poter etichettare quella scena è servito prima
verificare se le "tracce" del pannello corrispondono a persone reali. Non vi corrispondono.

#### La convenzione delle bounding box: `(top, right, bottom, left)`

Non è `[x1,y1,x2,y2]`: il primo record di una sessione 1920×1080 ha `bbox [324, 1521, 410, 1460]`
e 1521 è fuori da un'altezza di 1080. Testate le permutazioni plausibili su tutti i 739 record di
una sessione, **solo `(top, right, bottom, left)`** dà 739/739 riquadri validi (w mediana 62 px,
h 87 px). Riscontro empirico senza disegnare nulla: il video registrato è **già annotato**, quindi
si estraggono i pixel del riquadro e si confrontano con il record —

| | L | T | R | B |
| --- | --- | --- | --- | --- |
| pixel del riquadro nel video (frame 20) | 1454 | 314 | 1519 | 403 |
| record `face_id=1` letto come (T,R,B,L) | 1455 | 314 | 1517 | 401 |

Scarto di 1-2 px, dovuto alla compressione. La convenzione è dichiarata anche nel codice
(`core/detector.py` `FaceLocation`, `core/tracker.py`), ma qui è **misurata**.

#### `face_id` è l'indice del volto nel fotogramma, non una persona

`core/validation.py` lo assegna con `for face_id, d in enumerate(details)`. Con un solo soggetto
in scena vale sempre 0 e non cambia niente; **con un gruppo l'ordine varia fra fotogrammi**. Il
tracker del profilo optimized non aiuta: serve solo a riusare l'embedding, **non nomina i record**
— quindi l'instabilità c'è in **entrambi** i profili.

I soggetti sono indicati con l'etichetta di sedia della sessione (S1-S3 iscritti, U1-U2 non
iscritti): nel repo pubblico non compare alcun nome. S1 è il gemello iscritto.

| sessione | tracker | `face_id=0` copre | identità viste su `face_id=0` |
| --- | --- | --- | --- |
| gruppo-frontale standard | no | x 324…1497 | Sconosciuto 113, S1 19, S2 14, S3 5 |
| gruppo-frontale optTX2 | sì | x 353…1861 | Sconosciuto 184, S1 106, S3 25, S2 2 |

Raggruppare gli eventi per `face_id` mescolerebbe persone diverse, e l'identità assegnata a una
"traccia" così sarebbe **verità a terra inventata**.

#### Tracce ricostruite a posteriori (`core/review_tracks.py`)

Si riusa lo **stesso** tracker IoU del profilo optimized (`core/tracker.py`, `FaceTracker`,
IoU 0.3) in post-processing sui record ordinati per frame, con `max_age` allineato a
`_EVENT_GAP_FRAMES`. Il tracker viene fatto girare anche sui fotogrammi **senza rilevamenti**, che
è ciò che fa invecchiare una traccia attraverso un buco, come dal vivo.

Una traccia è marcata **non etichettabile** per tre motivi, tutti conservativi: meno di 3 frame;
densità sotto il 50% (`n` rilevamenti su `last-first+1` frame — la traccia è sopravvissuta solo
scavalcando buchi); salto di posizione fra fotogrammi consecutivi oltre mezza faccia. In UI compare
barrata e **rifiuta l'etichetta**: meglio non misurare che misurare una cosa inventata.

Sulle quattro sessioni frontali statiche la ricostruzione è netta — 5 tracce dominanti che coprono
il 96-99% dei record, persone ferme con separazione fra posizioni di 156-309 px contro un jitter
interno di 25-33 px. **Controllo sulle sessioni laterali** (dove i soggetti camminano): la
ricostruzione si frammenta pesantemente — l'IoU non aggancia chi si muove veloce — ma fra le tracce
giudicate sane **nessuna** mescola persone diverse. La regola rifiuta invece di inventare, che è il
comportamento voluto.

**Dove vivono tracce ed etichette**: `review_tracks.json` e `review_labels.json`, accanto a
`review_state.json` nella cartella della campagna. **Nessun `labels.jsonl` viene scritto dentro le
sessioni**: la copia dell'esperimento resta byte-identica (verificato con lo sha256 di tutti i
1022 file, prima e dopo). Le etichette di revisione entrano nel calcolo solo al momento delle
metriche, tramite `core/compare.py::_combine_metrics` e il parametro facoltativo `extra_labels` di
`compute_session_metrics` (con `None`, il default, il comportamento è identico a prima).

Nota collegata: in modalità archivio il calcolo metriche di una singola sessione ora avviene **in
memoria**, senza più scrivere `metrics.json` / `det_curve.csv` / `cmc.csv` dentro la cartella della
sessione — era l'ultima via per cui la revisione poteva modificare l'albero dati.

#### Collisioni di identità (`core/collisions.py`)

Due livelli, entrambi nell'export (`collisions.json`, `collisions.csv`, sezione in `REPORT.md`):

- **accettata** — due volti con lo stesso `predicted_person_id`, entrambi sotto soglia: la
  collisione è viva, è quella che si vede a schermo;
- **latente** — stesso `best_match_person_id` su due volti con almeno uno respinto: l'ambiguità
  c'è già, la nasconde solo la soglia.

Misure sulla campagna finale: **143 fotogrammi su 151 (95%)** nella frontale standard, **100 su
317 (32%)** nella frontale optTX2, sempre con l'identità di S1 (il gemello iscritto) su due volti. Le laterali non
hanno collisioni accettate ma ne hanno **375 latenti**. Il gemello non iscritto, nelle quattro
registrazioni frontali, sta sempre a distanza mediana **0.46-0.51** contro lo **0.21-0.27** del
gemello iscritto: esattamente sul confine di decisione (soglia 0.50). Con `buffalo_l` viene
accettato nel 95% dei fotogrammi, con `buffalo_s` nel 33%.

**Osservazione architetturale** (documentata, *non* implementata — l'esperimento è concluso e la
pipeline di inferenza non va toccata): l'identità è assegnata **indipendentemente per ogni volto**,
senza vincolo di unicità per fotogramma. In un controllo accessi due persone identificate insieme
come la stessa è una condizione logicamente impossibile, e il sistema non la segnala.
**Lavori futuri**: assegnamento uno-a-uno per fotogramma (costo minimo sulle distanze invece di un
argmin indipendente per volto), oppure un flag di ambiguità quando due volti condividono lo stesso
best-match sotto soglia.

#### Trattamento nelle metriche

Le due sessioni frontali di gruppo **non contribuivano a nessun numero**: nessuna verità a terra nei
record, nessun `labels.jsonl`, quindi `labelled_detections: 0` e `total_events: 0`. Etichettarle
per traccia **aggiunge** una misura che mancava, non corregge un numero sbagliato. L'export ora
riporta anche una vista **per strato di protocollo** (`attraversamento-singolo` contro
`gruppo-statico`), perché una posa statica prolungata e un attraversamento non sono la stessa cosa
e un aggregato che le fonde senza dirlo le confonde.

#### Limite scoperto: verità a terra per-frame nelle sessioni di gruppo *laterali*

Le due sessioni di gruppo laterali sono registrate come `crossing`, quindi la verità a terra del
soggetto dichiarato viene applicata **a tutti i volti del fotogramma**: in 189 fotogrammi su 189
con più volti, cinque persone diverse portano la stessa etichetta. Non è un difetto del
riconoscimento ma dell'etichettatura automatica, e quelle due sessioni **sono dentro** le metriche
pubblicate. Impatto misurato togliendole dall'aggregato: FNIR standard 0.3846 → 0.3611, optimized
0.5676 → 0.5556; EER 0.1445 → 0.1389 e 0.1644 → 0.1528. Le tracce non sono ricostruibili in modo
affidabile (soggetti in movimento, frammentazione), quindi la strada coerente è **escluderle dal
calcolo quantitativo** registrandone il motivo — decisione dell'operatore, non automatica.


#### Correzioni a posteriori della verità a terra

Un'etichetta assegnata in revisione è di tre tipi, registrati per ciascuna detection in
`review_labels.json`: **assegnazione** (prima non c'era GT), **conferma** (coincide con quella
dichiarata), **correzione** (contraddice la GT dichiarata a monte). Una correzione conserva il
**valore originale** e il **motivo**, e il server la rifiuta se il motivo manca. Lo stato di
revisione registra per la sessione un campo `gt_correction` (motivo, tipo d'errore, numero di
etichette corrette), che finisce nell'export insieme al resto di `review_state.json`.

Il pannello riconosce da solo il caso: se l'identità scelta contraddice la GT del record chiede il
motivo prima di salvare, e mostra l'etichetta solo dopo che il server l'ha registrata. L'endpoint
storico `/api/validation/<sid>/labels`, che scrive `labels.jsonl` dentro la sessione, ora risponde
**409 in modalità archivio**: le sessioni dei gruppi senza `campaign.json` ci ricadevano e potevano
scrivere nella copia dell'esperimento.

#### Gemelli: la soglia può separarli? (`core/twin_analysis.py`)

Per ogni identità iscritta X che collide in una sessione di gruppo si confrontano tre distribuzioni
della distanza dal template di X: il **genuino** (la traccia che è X), l'**impostore** (la traccia
che non è X ma ha X come best-match) e il **riferimento**, cioè gli **attraversamenti singoli** di X
nello stesso profilo, dove la verità a terra è certa. Nel riferimento entrano solo sessioni con un
solo soggetto dichiarato e solo fotogrammi con un solo volto: dove la GT è stampata su più volti non
si sa quale sia X. Il prezzo di ogni soglia si misura sugli attraversamenti, per fotogramma e
**per evento** (maggioranza, come le metriche). Alla soglia operativa il conteggio coincide con la
metrica ufficiale (5/12 standard, 2/12 optimized).

| profilo | iscritto nel gruppo (med) | gemello (med, min) | iscritto che attraversa (med) | eventi corretti a 0.50 | con il gemello sempre respinto |
| --- | --- | --- | --- | --- | --- |
| standard | 0.208 | 0.468, 0.411 | **0.530** | 5/12 | **0/12** (soglia 0.411) |
| optimized | 0.272 | 0.507, 0.470 | **0.602** | 2/12 | 2/12 (soglia 0.470) |

**Lettura.** Dentro la sessione di gruppo i due gemelli sono separabili: una soglia a 0.41 respinge
sempre il non iscritto e accetta ancora il 97% dei fotogrammi dell'iscritto. Nel sistema non lo
sono: **il gemello fermo e frontale è più vicino al template di quanto lo sia l'iscritto stesso
mentre cammina**. Con `buffalo_l` respingere il gemello azzera gli attraversamenti riconosciuti
dell'iscritto, da 5/12 a 0/12. Con `buffalo_s` non costa eventi solo perché l'iscritto è già
riconosciuto in appena 2 attraversamenti su 12. Non è un problema di taratura: le distribuzioni si
sovrappongono **fra condizioni**. La conclusione regge anche scambiando i gemelli: il non iscritto
avrebbe allora distanza minima 0.17-0.23 e respingerlo richiederebbe una soglia ancora più bassa.

Finché le tracce dei gemelli non sono etichettate in revisione l'analisi usa un'ipotesi
provvisoria (la traccia più vicina al template è l'iscritto) e lo dichiara nell'export; con le
etichette usa quelle.

#### Regola di esclusione, applicata identica a tutte

Nessuna sessione si esclude per l'esito del modello. **Ambito**: le sessioni con almeno due soggetti
dichiarati a monte — definito dal protocollo, non da quello che il modello ha fatto. **Criterio**:
copertura delle tracce sane inferiore all'80% dei record, oppure nessun rilevamento: senza tracce
affidabili la verità a terra per volto non è ricostruibile, e assegnarla sarebbe inventarla. Le
coperture osservate sono 2%, 13%, 69% da una parte e 97%, 99%, 99% dall'altra: qualunque soglia fra
70% e 96% dà la stessa classificazione.

| sessione (profilo) | copertura | criterio | esito attuale | proposta |
| --- | --- | --- | --- | --- |
| gruppo-laterale (standard) | 2% | soddisfatto | 1 corretto, 2 mancati, 1 non-mate corretto | escludere |
| gruppo-laterale (optimized) | 13% | soddisfatto | 1 mancato | escludere |
| prova di gruppo (standard) | 69% | soddisfatto | nessun evento | già esclusa |
| gruppo-laterale vuota (optimized) | — | nessun rilevamento | nessun evento | già esclusa |
| gruppo-frontale (standard) | 99% | non soddisfatto | nessun evento | etichettabile |
| gruppo-frontale (optimized) | 97% | non soddisfatto | nessun evento | etichettabile |
| gruppo-frontale, soggetti dichiarati incompleti (optimized) | 99% | non soddisfatto | nessun evento | da correggere |

Il criterio colpisce una sessione laterale per profilo. Togliendo le due laterali: FNIR standard
0.3846 → 0.3611, optimized 0.5676 → 0.5556; EER 0.1445 → 0.1389 e 0.1644 → 0.1528. Il FPIR non
cambia e resta sostenuto dagli **attraversamenti singoli** dei non iscritti. L'export riporta la
regola, la tabella e l'esito che ogni sessione avrebbe avuto (`group_inventory.json`, sezione nel
`REPORT.md`). **L'esclusione resta un'azione dell'operatore**: il pannello la propone con motivo
precompilato e chiede conferma.

#### Perché le tracce delle sessioni laterali non si ricostruiscono

Il sistema elabora **1.5-3 fotogrammi al secondo** (standard 1.5, optimized 2.7-3.1). Fra due
fotogrammi elaborati una persona che cammina si sposta più della larghezza del proprio volto,
quindi l'associazione per sovrapposizione non la aggancia e la spezza in centinaia di frammenti:
752 tracce di cui 723 ambigue in una laterale, 648 di cui 644 nell'altra. Il pannello li rifiuta
invece di inventarli. Nelle frontali le persone stanno ferme e la frequenza bassa non conta: 97-99%
dei record in tracce sane. Un tracker offline con previsione del moto non risolverebbe: a quella
frequenza, con un gruppo che cammina compatto, finirebbe per inventare le associazioni.

Anche la GT delle laterali non è recuperabile: è la selezione del soggetto fatta dall'operatore
durante la corsa, non una verità per volto. In una delle due vale lo stesso soggetto per l'intera
sessione, 325 fotogrammi con in media 3.1 volti l'uno.

#### Etichettare per traccia: tre difetti del pannello corretti

1. **L'evento corrente si deduceva dal fotogramma.** Con un gruppo in scena tutte le tracce
   iniziano allo stesso frame, quindi cliccare una riga qualsiasi selezionava sempre la stessa
   traccia, e "evento successivo" saltava le altre perché cercava il primo evento che inizia
   *dopo*. In una frontale di gruppo si poteva etichettare una persona su cinque. Ora la selezione
   è esplicita e la navigazione procede per posizione nella lista.
2. **I tasti 0-9 sparivano in silenzio** quando il focus era su un menu a tendina (camera,
   velocità, filtro), che in più cambiava opzione. Ora i menu rilasciano il focus dopo la scelta e
   un numero premuto su un menu va comunque all'etichettatura.
3. **Il salvataggio confermava solo gli errori.** Ora ogni salvataggio mostra *"✓ T3 → Non-mate ·
   151 detection salvate"*, il badge conta le tracce sane etichettate e il server scrive ogni
   salvataggio nel log.

L'identità si assegna alla **traccia intera**, non al singolo evento. La tabella **"Tracce da
etichettare"** mostra solo le tracce sane, da sinistra a destra, con una miniatura testa e spalle
ritagliata al volo dal fotogramma centrale; nessuna immagine viene salvata. Le miniature vengono dal
video registrato, quindi riquadri e nomi del sistema sono impressi.

#### Controlli automatici sulla verità a terra

I controlli **segnalano e bloccano gli errori, ma non assegnano mai un'identità**.

- **Unicità per fotogramma**, bloccante nel pannello e nel server (409): una persona iscritta non
  può essere la verità a terra di due volti dello stesso fotogramma. È lo stesso vincolo che manca
  al riconoscimento, applicato almeno alla GT. Conta solo ciò che è etichettato in revisione: la GT
  dichiarata delle sessioni `crossing`, stampata su tutti i volti, è il problema che la regola di
  esclusione gestisce.
- **Persone in scena e soggetti dichiarati**: le tracce sane presenti per almeno il 10% della
  sessione, confrontate con i soggetti dichiarati.
- **Completezza**: le tracce sane senza etichetta compaiono nell'inventario e nel `REPORT.md`, così
  un'etichettatura a metà non passa inosservata.
- **Posizioni fra riprese, solo come informazione**: il report elenca dove stanno le persone in
  ciascuna ripresa frontale. Non vengono usate per copiare etichette, perché due gemelli possono
  scambiarsi di posto fra una ripresa e l'altra, e una delle riprese ha già una disposizione diversa.

#### Un evento per persona anche fra i non iscritti

Gli eventi si costruiscono per (camera, identità vera): per gli iscritti funziona, perché
un'identità è una persona, ma **tutti i non iscritti condividono la stessa chiave**. Due non
iscritti presenti insieme nella stessa scena — nella frontale di gruppo, il gemello e lo
sconosciuto — diventavano **una sola ricerca**. Nel profilo standard il gemello, accettato come
l'iscritto nel 95% dei fotogrammi, sommato allo sconosciuto mai accettato scendeva al 48%, e il
falso positivo spariva nella maggioranza. È una violazione dell'unità di analisi: un evento deve
essere una persona.

La correzione è minima. Quando la revisione ha ricostruito le tracce, la traccia arriva alle
metriche insieme all'etichetta, e i non iscritti si separano per persona. Senza traccia — cioè in
tutte le sessioni registrate con un soggetto alla volta — la chiave resta quella di prima. La
maggioranza non cambia. Verificato confrontando, sessione per sessione, il codice precedente con
quello nuovo a parità di etichette: **144 sessioni su 146 identiche al bit**, cambiano solo le due
frontali di gruppo.

#### Esito finale della revisione (campagna "Esperimento Finale")

Etichettatura delle due frontali di gruppo completata: 5 tracce valide su 5 per sessione, 2.227
detection, nessun conflitto di unicità. In entrambe le riprese il gemello iscritto (S1) sta nella
stessa posizione e il non iscritto in quella accanto: le due riprese sono coerenti fra loro e con
l'ipotesi per distanza usata finché le etichette mancavano.

Esclusioni applicate dall'operatore: le due laterali di gruppo per la regola (GT non recuperabile);
la frontale di gruppo con i soggetti dichiarati incompleti come **ripresa scartata**, perché è stata
rifatta e tenerla darebbe due frontali di gruppo al profilo optimized contro una allo standard. In
totale 146 sessioni incluse, 10 escluse.

| profilo | eventi mate / non-mate | FPIR | FNIR | EER | Rank-1 |
| --- | --- | --- | --- | --- | --- |
| standard | 39 / 38 | **2.63%** (1/38) | 33.33% (13/39) | 15.59% | 100% |
| optimized | 39 / 38 | 0.00% (0/38) | 51.28% (20/39) | 15.59% | 100% |

Rispetto all'export precedente alla revisione dei gruppi: FNIR −5.1 punti (standard) e −5.5
(optimized), perché le laterali con la GT stampata su tutti i volti non contano più gli altri volti
come ricerche fallite dell'iscritto. L'unico falso positivo della campagna è **il gemello**,
nella posa statica di gruppo con `buffalo_l`. Negli attraversamenti singoli il FPIR è 0/36 in
entrambi i profili. Con `buffalo_s` il gemello è accettato solo nel 33% dei fotogrammi e l'evento
resta corretto.

L'EER coincide nei due profili per la granularità di 77 eventi: in entrambi il punto d'incrocio
cade a 6/38 falsi accettati e 6/39 mancati, ma a soglie diverse (0.583 e 0.623). Non è un artefatto
del calcolo, ma ricorda che con questa numerosità l'EER si muove a passi di circa 2.6 punti.

#### Volto di sfondo negli attraversamenti singoli

Sei attraversamenti singoli consecutivi dello stesso iscritto (profilo optimized) hanno un secondo
volto fisso sullo sfondo — alto circa 33 px, sempre "Sconosciuto" a distanza 0.90-0.99 — che
eredita la GT del soggetto, come ogni volto di una sessione `crossing`. Ricalcolati togliendo quel
volto, **il verdetto non cambia in nessuno dei sei**. Il difetto è reale ma non incide a livello di
evento: resta documentato, nessuna sessione viene esclusa. Le sessioni a soggetto singolo sono fuori
dall'ambito della regola qui sopra.

---

## 12. Bot Telegram

Notifiche per soggetti **sconosciuti** + iscrizione da messaggio. Layer di messaggistica **intercambiabile** (`Notifier` astratto → un backend WhatsApp si aggiungerebbe senza toccare la detection). Disattivo di default.

**`core/notifier.py`:** `TelegramNotifier` (pyTelegramBotAPI). Alert **solo testuali** (camera + ora + riferimento breve), **nessuna immagine** — coerente col design. Pulsanti inline **Autorizza/Nega**; su Autorizza il bot chiede il **nome**, poi iscrive (template cifrato + consenso) e chiama `force_reload()` → riconosciuto subito. Risponde solo al `chat_id` configurato.

**Qualità degli alert (tarata sul campo):**

- **Warm-up** (`UNKNOWN_ALERT_WARMUP=15s`): nessun alert nei primi secondi dall'avvio (la webcam regola l'esposizione → "sconosciuti" spuri).
- **Debounce con grace period** (`UNKNOWN_ALERT_MIN_DURATION=1s`): serve ≥1s di "sconosciuto" *continuo* prima di allertare, ma un singolo frame perso (flicker del rilevatore) non azzera il timer → un mezzo secondo di testa girata non fa scattare nulla.
- **Un alert alla volta**: finché non risolvi (Autorizza/Nega/nome) non ne arrivano altri (TTL 180s), più un `UNKNOWN_ALERT_COOLDOWN=10s`.
- **Embedding fresco**: al momento del nome il bot cattura l'embedding dal frame corrente (volto reale frontale) invece del template "vecchio" da quando eri sconosciuto → la camera passa da Sconosciuto al nome quasi subito.

La pipeline accumula gli embedding sconosciuti in un buffer per camera e invia l'alert in un **thread separato** (non blocca il loop di elaborazione).

---

## 13. Containerizzazione

Due Dockerfile, perché x86 e Jetson hanno esigenze opposte sul fronte CUDA/ONNX:

| Target | File | Base | CUDA/cuDNN + onnxruntime | Esecuzione |
| --- | --- | --- | --- | --- |
| x86-64 + CUDA 12 (RTX) | `Dockerfile` | `nvidia/cuda:12.4.1-cudnn-runtime` | dal base (CUDA+cuDNN) + `onnxruntime-gpu` pip; **multi-stage** | `--gpus all` / `docker compose` |
| Jetson Orin (L4T r36) | `Dockerfile.jetson` | `dustynv/onnxruntime:r36.x` | già nel base jetson-containers | `--runtime nvidia` |
| Jetson TX2 (L4T r32.7) | `Dockerfile.jetson` | `dustynv/onnxruntime:r32.7.1` | già nel base jetson-containers | `--runtime nvidia` |

- **x86 (`Dockerfile`, multi-stage):** stage `builder` con build-tools compila le dipendenze in un venv; lo stage finale copia solo il venv → niente build-tools nell'immagine. Il base **`cudnn-runtime`** è scelto perché il provider CUDA di onnxruntime si linka a *tutte* le librerie CUDA + cuDNN (un base senza cuDNN fa ripiegare silenziosamente su CPU). Immagine validata con inferenza GPU reale; pubblicata come **`t018/faceid:x86-cuda`** su Docker Hub. Compose con riserva GPU NVIDIA e volumi `faceid-data` (`/data`) e `faceid-models` (`~/.insightface`).
- **Jetson (`Dockerfile.jetson`):** parte da una base **jetson-containers** (`dustynv/onnxruntime:<L4T>`) che fornisce CUDA+cuDNN+onnxruntime+OpenCV compilati per la L4T del device (i wheel pip x86 non valgono su ARM/L4T); aggiunge solo app + dipendenze pure-Python. Va **costruito ed eseguito sul device** (`--runtime nvidia`). Per TX2 (Python 3.6) lo stack scientifico può richiedere una base più completa (`dustynv/l4t-ml`).
- **Multi-arch index:** `scripts/publish_manifest.sh` combina i tag per-arch già pushati in un image index (`docker buildx imagetools create`) → `docker pull t018/faceid` sceglie amd64 (PC) o arm64 (Orin) in automatico. Il TX2, anch'esso `linux/arm64`, non condivide lo slot con l'Orin: resta tag esplicito (`t018/faceid:jetson-tx2`).
- **Windows:** resta **installazione nativa** (massime prestazioni CUDA), non containerizzata.

I comandi build/run per ogni target sono nel [README](README.md#-installazione) e negli header di `Dockerfile` / `Dockerfile.jetson`.

---

## 14. Argomenti da Studiare per la Presentazione

### LIVELLO 1 — Fondamentali (obbligatori)

#### 1.1 Computer Vision di base

- **Cos'è un'immagine digitale**: matrice di pixel, canali BGR/RGB, risoluzione
- **OpenCV**: libreria per elaborazione immagini, `cv2.VideoCapture`, `cv2.imencode`
- **Frame rate (FPS)**: fotogrammi al secondo, perché è importante in real-time

**Domanda tipica:** *"Come funziona la cattura video?"*
→ `CameraStream` apre la webcam con OpenCV in un thread separato e legge frame in loop. Il thread è separato perché `read()` è bloccante.

---

#### 1.2 Face Detection

- **Cosa fa**: trova i rettangoli delimitatori (bounding box) dei volti in un'immagine
- **SCRFD**: detector convoluzionale efficiente (*Sample and Computation Redistribution for Face Detection*) usato dal pacchetto buffalo_l di InsightFace — rileva volti a scale diverse
- **Landmark facciali**: 5 punti chiave (occhi, naso, angoli bocca) usati per allineare il volto prima del riconoscimento

**Domanda tipica:** *"Come individua i volti nell'immagine?"*
→ InsightFace usa SCRFD, una rete neurale convoluzionale addestrata su milioni di volti. Output: bbox + 5 landmark per ogni volto trovato.

---

#### 1.3 Face Recognition con ArcFace

- **Embedding (o feature vector)**: vettore numerico che rappresenta le caratteristiche di un volto — nel progetto 512 dimensioni float32
- **ArcFace**: architettura ResNet-100 addestrata con *additive angular margin loss* per massimizzare la distanza tra classi diverse e minimizzarla tra campioni della stessa classe
- **Normalizzazione L2**: tutti gli embedding vengono proiettati sulla sfera unitaria (norma = 1) — e la **media** di più embedding va **rinormalizzata** (la media di vettori unitari è più corta di 1)
- **Perché 512 dimensioni?** Compromesso tra potere discriminativo e velocità di confronto

**Domanda tipica:** *"Come distingue una persona da un'altra?"*
→ ArcFace converte il volto in un vettore di 512 numeri. La "posizione" di questo vettore nello spazio 512D è unica per ogni persona. Confrontiamo le posizioni invece delle immagini.

---

#### 1.4 Cosine Similarity e Distance

- **Prodotto scalare normalizzato**: `similarity = a · b` (con `||a|| = ||b|| = 1`)
- **Cosine distance**: `d = 1 - similarity` → 0 = identici, 2 = opposti
- **Soglia (threshold)**: 0.5 significa "accetto come match se la distanza è < 0.5"
- **Perché cosine e non euclidea?** Gli embedding ArcFace sono ottimizzati per la distanza angolare

**Domanda tipica:** *"Come decide se è la stessa persona?"*
→ Calcola la cosine distance tra l'embedding del volto rilevato e tutti gli embedding nel database. Se la distanza minima è sotto la soglia 0.5, è un match.

---

#### 1.5 Localizzazione su mappa (tracking)

- **Omografia**: trasformazione proiettiva 3×3 tra due piani — qui dal piano del pavimento visto dalla camera alla planimetria; stimata da ≥4 corrispondenze con `cv2.findHomography`
- **Modello pinhole e distanza da dimensione nota**: un oggetto di dimensione fisica nota (il viso) appare grande in pixel in modo inversamente proporzionale alla distanza → `d = k / h_px`
- **Coordinate polari**: posizione = camera + distanza × direzione (angolo dal centro dell'inquadratura)
- **Minimi quadrati**: come si stimano heading/FOV/k da pochi campioni di riferimento
- **EMA (Exponential Moving Average)**: filtro che liscia il rumore delle misure (`s_t = α·x_t + (1−α)·s_{t−1}`)

**Domanda tipica:** *"Come fai a sapere dove si trova la persona nella stanza?"*
→ Se la camera vede il pavimento, un'omografia mappa i pixel a terra sulla planimetria. Se non lo vede (webcam da scrivania), si stima la distanza dalla dimensione del volto (modello pinhole) e l'angolo dalla posizione orizzontale nel frame: coordinate polari rispetto alla camera, calibrate mettendosi in 2-3 punti noti.

---

### LIVELLO 2 — Architettura Software

#### 2.1 Threading in Python

- **GIL (Global Interpreter Lock)**: Python esegue un thread Python alla volta, ma l'I/O e il codice C (OpenCV, NumPy) rilasciano il GIL
- **Thread per la camera**: necessario perché `VideoCapture.read()` blocca in attesa del frame
- **Lock e Queue**: `threading.Lock` per proteggere dati condivisi, `queue.Queue` per comunicazione thread-safe tra worker e Flask
- **Double-checked locking**: l'inizializzazione del modello InsightFace è protetta da lock per evitare doppia init da più camera-thread

**Domanda tipica:** *"Perché usi più thread?"*
→ La camera, la pipeline di riconoscimento e il server web devono girare in parallelo. Un singolo thread sarebbe sequenziale e il sistema andrebbe a 1-2 FPS.

---

#### 2.2 Flask e Protocolli Web

- **MJPEG**: protocollo multipart che invia frame JPEG in sequenza sulla stessa connessione HTTP. Il browser mostra "video" ma in realtà è una serie di immagini
- **SSE (Server-Sent Events)**: connessione HTTP long-lived, il server invia eventi JSON in push al browser. Più semplice di WebSocket per flussi unidirezionali
- **REST API**: endpoints `/api/persons`, `/api/enroll/*`, `/api/calibration/*` seguono architettura REST (GET, POST, DELETE)
- **Lazy encoding**: i frame vengono codificati in JPEG solo se c'è almeno un viewer collegato allo stream

---

#### 2.3 SQLAlchemy ORM

- **ORM (Object-Relational Mapping)**: mappa classi Python a tabelle SQL
- **Repository pattern**: tutta la logica SQL è in `repository.py`, i moduli business logic non scrivono mai SQL grezzo
- **Session e transaction**: `get_session()` è un context manager che fa commit automatico o rollback in caso di errore
- **Tipi nativi**: i valori NumPy (`numpy.int64`, `numpy.float32`) vanno convertiti in tipi Python nativi prima del salvataggio, altrimenti il driver SQLite li serializza come BLOB

---

#### 2.4 ONNX Runtime e GPU

- **ONNX (Open Neural Network Exchange)**: formato portabile per modelli di rete neurale
- **Execution Providers**: ONNX Runtime supporta diversi backend — `CUDAExecutionProvider` (NVIDIA GPU), `CPUExecutionProvider` (fallback)
- **Perché GPU è più veloce?** Migliaia di core paralleli per operazioni matriciali vs decine di core CPU

---

### LIVELLO 3 — Privacy e Sicurezza

#### 3.1 GDPR e Dati Biometrici

- **Articolo 9**: i dati biometrici sono "categoria speciale" — richiedono consenso esplicito
- **Articolo 17**: diritto all'oblio — l'utente può chiedere cancellazione completa dei propri dati
- **Privacy by design (Art. 25)**: la protezione deve essere integrata nel sistema, non aggiunta dopo

**Domanda tipica:** *"Questo sistema è legale?"*
→ Sì se: (1) c'è consenso esplicito per ogni persona, (2) i dati sono cifrati, (3) c'è un meccanismo di cancellazione, (4) i dati vengono eliminati dopo la scadenza configurata. Il tracking della posizione va dichiarato nella finalità del consenso.

---

#### 3.2 Crittografia Fernet

- **AES-128-CBC**: cifratura simmetrica a blocchi — lo stesso segreto cifra e decifra
- **HMAC-SHA256**: codice di autenticazione — garantisce che il ciphertext non sia stato manomesso
- **Fernet**: combina AES + HMAC in un formato standardizzato e sicuro
- **Key derivation**: la password (stringa) viene hashata con SHA-256 per ottenere una chiave di 32 byte uniforme

---

#### 3.3 Sicurezza Web

- **Basic Auth + timing attack**: il confronto della password usa `hmac.compare_digest` (tempo costante) per non rivelare informazioni dal tempo di risposta
- **CSRF e `Sec-Fetch-Site`**: i browser moderni dichiarano l'origine della richiesta in un header non falsificabile — le richieste mutanti cross-site vengono rifiutate
- **Security headers**: `nosniff` (no MIME-sniffing), `X-Frame-Options: DENY` (no clickjacking), `Referrer-Policy`

---

### LIVELLO 4 — Domande Avanzate Possibili

| Domanda | Risposta sintetica |
| --- | --- |
| *Quante persone può gestire?* | Praticamente illimitato. Il confronto è una moltiplicazione matrice-vettore O(N×512), scalabile a migliaia. |
| *Può essere ingannato con una foto?* | ArcFace è vulnerabile a spoofing 2D senza liveness detection. Il progetto non implementa anti-spoofing (fuori scope). |
| *Perché calcoli la media di 5 campioni?* | Un singolo embedding può essere rumoroso (posa, illuminazione). La media di 5 campioni, rinormalizzata L2, è più robusta. |
| *Cosa succede se due persone hanno facce simili?* | Il threshold 0.5 è calibrato per avere falsi positivi <1%. Può essere abbassato (più restrittivo) aumentando però i falsi negativi. |
| *Perché non salvare le immagini invece degli embedding?* | Gli embedding sono più leggeri (2 KB vs centinaia di KB), non permettono di ricostruire il volto originale e sono facili da cifrare. |
| *Cosa succede se si perde la chiave crittografica?* | Tutti gli embedding diventano inutilizzabili. Le persone devono essere re-iscritte. |
| *Perché usare InsightFace invece di face_recognition?* | InsightFace (ArcFace) è più accurato (errore ~0.1% su LFW vs ~0.5% di face_recognition/dlib), supporta GPU nativamente e ha modelli aggiornati. |
| *Quanto è precisa la posizione sulla mappa?* | A livello di zona, non di centimetri: il volto sta ~1.5 m sopra il piano modellato e la sua dimensione varia ±10% tra persone. Lo smoothing EMA riduce il jitter. |
| *Perché due modalità di calibrazione?* | L'omografia richiede punti sul pavimento: se la camera non lo inquadra è geometricamente inapplicabile. La modalità polare usa la dimensione del volto come riferimento metrico e funziona con qualunque inquadratura. |

---

### Schema Riassuntivo Studio

```text
FONDAMENTALI (studia per primo)
│
├── Come funziona un'immagine digitale
├── Cos'è una rete neurale convoluzionale (CNN) — concetto base
├── Face Detection (SCRFD, bounding box, landmark)
├── Face Embedding (ArcFace, vettore 512D, normalizzazione L2)
├── Cosine Similarity / Distance
├── Soglia di matching (threshold, false positive, false negative)
└── Localizzazione: omografia · pinhole/distanza dal viso · coordinate polari · EMA

ARCHITETTURA (studia dopo)
│
├── Threading Python (perché, Lock, Queue, double-checked locking)
├── Flask (HTTP, MJPEG, SSE, REST)
├── SQLAlchemy ORM (tabelle, sessioni, repository pattern)
└── ONNX Runtime + CUDA (execution providers, GPU speedup)

PRIVACY E SICUREZZA (studia per la parte legale)
│
├── GDPR Art. 9 (dati biometrici, consenso)
├── GDPR Art. 17 (diritto all'oblio)
├── GDPR Art. 25 (privacy by design)
├── Cifratura simmetrica (AES, chiave, ciphertext) + HMAC
└── Sicurezza web (Basic Auth, CSRF, security headers)
```

---

*Documentazione aggiornata il 18/06/2026.*
