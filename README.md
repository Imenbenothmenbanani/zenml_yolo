# 🚀 ZenML Computer Vision Pipeline - YOLO Object Detection

> **TP5 MLOps** - Pipeline d'entraînement YOLO avec ZenML, MLflow et MinIO

[![ZenML](https://img.shields.io/badge/ZenML-v0.91.2-orange)](https://zenml.io/)
[![MLflow](https://img.shields.io/badge/MLflow-v3.6.0-blue)](https://mlflow.org/)
[![YOLO](https://img.shields.io/badge/YOLOv8-ultralytics-green)](https://github.com/ultralytics/ultralytics)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](https://docker.com/)

## 📋 Table des Matières

- [Vue d'ensemble](#-vue-densemble)
- [Architecture](#-architecture)
- [Prérequis](#-prérequis)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Utilisation](#-utilisation)
- [Résultats](#-résultats)
- [Structure du Projet](#-structure-du-projet)
- [Captures d'écran](#-captures-décran)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Vue d'ensemble

Ce projet implémente un **pipeline MLOps complet** pour l'entraînement de modèles de détection d'objets YOLOv8 en utilisant les technologies suivantes :

| Composant | Technologie | Rôle |
|-----------|-------------|------|
| **Orchestration** | ZenML | Gestion des pipelines ML |
| **Tracking** | MLflow | Suivi des expériences et métriques |
| **Stockage** | MinIO (S3) | Stockage des artefacts |
| **Modèle** | YOLOv8 Nano | Détection d'objets |
| **Infrastructure** | Docker Compose | Déploiement des services |

### Fonctionnalités Clés

- ✅ **Pipeline reproductible** avec versioning des données (DVC)
- ✅ **Tracking des expériences** avec MLflow (hyperparamètres, métriques, artefacts)
- ✅ **Interface web** ZenML Server pour visualiser les runs
- ✅ **Comparaison de modèles** avec différents hyperparamètres
- ✅ **Service Accounts** pour authentification automatisée

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ZenML Server                             │
│                     http://localhost:8080                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────┐    ┌──────────────────┐                   │
│  │ prepare_tiny_    │    │   train_yolo_    │                   │
│  │   coco_dataset   │───▶│      tiny        │───┐               │
│  └──────────────────┘    └──────────────────┘   │               │
│                                                  │               │
│                          ┌──────────────────────▼───────────┐   │
│                          │    summarize_yolo_experiment     │   │
│                          └──────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
            ┌───────────┐   ┌───────────┐   ┌───────────┐
            │  MLflow   │   │   MinIO   │   │  MySQL    │
            │ :5000     │   │ :9001     │   │ (ZenML)   │
            └───────────┘   └───────────┘   └───────────┘
```

### Pipeline Steps

1. **`prepare_tiny_coco_dataset`** - Prépare le dataset tiny_coco (40 train / 10 val images)
2. **`train_yolo_tiny`** - Entraîne YOLOv8n avec les hyperparamètres spécifiés
3. **`summarize_yolo_experiment`** - Résume les résultats et affiche le lien MLflow

---

## 📦 Prérequis

- **Python 3.10+**
- **Docker Desktop** avec Docker Compose
- **Git** (optionnel, pour versioning)
- **4 GB RAM** minimum

---

## ⚙️ Installation

### 1. Cloner le repository

```bash
git clone https://github.com/votre-repo/zenml-cv-yolo.git
cd zenml-cv-yolo
```

### 2. Créer l'environnement virtuel

```bash
# Windows
python -m venv .venv
.\.venv\Scripts\activate

# Linux/macOS
python -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Lancer l'infrastructure Docker

```bash
docker-compose up -d
```

Cela démarre :
- **ZenML Server** → http://localhost:8080
- **MLflow** → http://localhost:5000
- **MinIO Console** → http://localhost:9001

### 5. Configurer ZenML

Créez un compte admin sur http://localhost:8080 puis :

```bash
# Via API Key (recommandé)
$env:ZENML_STORE_URL = "http://localhost:8080"
$env:ZENML_STORE_API_KEY = "votre_api_key"

# Initialiser le projet
zenml init
```

---

## 🔧 Configuration

### Variables d'environnement

| Variable | Description | Valeur par défaut |
|----------|-------------|-------------------|
| `MLFLOW_TRACKING_URI` | URL du serveur MLflow | `http://localhost:5000` |
| `ZENML_STORE_URL` | URL du serveur ZenML | `http://localhost:8080` |
| `ZENML_STORE_API_KEY` | Clé API pour authentification | - |

### Credentials par défaut

| Service | Utilisateur | Mot de passe |
|---------|-------------|--------------|
| ZenML Server | `admin` | `ZenML@2024!` |
| MinIO | `minio` | `minio12345` |

### Configuration du dataset

Le fichier `configs/tiny_coco.yaml` définit le dataset :

```yaml
path: data/tiny_coco
train: images/train
val: images/val
names:
  0: person
```

---

## 🚀 Utilisation

### Générer le dataset tiny_coco

```bash
python tools/make_tiny_person_from_coco128.py
```

### Exécuter le pipeline baseline

```bash
python -m src.zenml_pipelines.run_yolo_pipeline_baseline
```

### Exécuter la grille d'hyperparamètres

```bash
python -m src.zenml_pipelines.run_yolo_pipeline_grid
```

Cette commande lance **4 configurations** :

| Run Name | Epochs | Image Size |
|----------|--------|------------|
| `zenml_yolo_tiny_e3_320` | 3 | 320 |
| `zenml_yolo_tiny_e5_320` | 5 | 320 |
| `zenml_yolo_tiny_e3_416` | 3 | 416 |
| `zenml_yolo_tiny_e5_416` | 5 | 416 |

---

## 📊 Résultats

### Comparaison des Runs

| Configuration | mAP50 | mAP50-95 | Precision | Recall | Duration |
|---------------|-------|----------|-----------|--------|----------|
| e3_320 | 0.277 | 0.202 | 0.009 | 0.742 | 16.8s |
| e5_320 | 0.292 | 0.220 | 0.008 | 0.677 | 25.3s |
| e3_416 | 0.299 | 0.252 | 0.008 | 0.742 | 23.0s |
| **e5_416** | **0.346** | **0.285** | 0.008 | 0.806 | 38.4s |

### Analyse

- **Meilleur modèle** : `e5_416` avec mAP50 = 0.346
- **Impact de la taille d'image** : +7% mAP50 avec imgsz 416 vs 320
- **Impact des epochs** : +5% mAP50 avec 5 epochs vs 3 epochs
- **Compromis** : Le modèle 416 prend ~2x plus de temps mais offre de meilleures performances

---

## 📁 Structure du Projet

```
zenml-cv-yolo-main/
├── 📄 docker-compose.yml      # Infrastructure Docker
├── 📄 dvc.yaml                # Configuration DVC
├── 📄 requirements.txt        # Dépendances Python
├── 📄 mlflow.env              # Variables MLflow
│
├── 📂 configs/
│   └── tiny_coco.yaml         # Config YOLO pour le dataset
│
├── 📂 data/
│   ├── tiny_coco/             # Dataset généré
│   │   ├── images/
│   │   └── labels/
│   └── coco128/               # Dataset source
│
├── 📂 docs/
│   └── images/                # Screenshots
│
├── 📂 reports/
│   └── templates/             # Templates de rapport
│
├── 📂 runs/
│   └── train/                 # Résultats d'entraînement YOLO
│
├── 📂 scripts/
│   ├── run_grid.cmd           # Script Windows
│   ├── run_grid.ps1           # Script PowerShell
│   └── run_zenml_pipeline.sh  # Script Linux
│
├── 📂 src/
│   ├── __init__.py
│   ├── train_cv.py            # Script d'entraînement YOLO
│   │
│   ├── 📂 zenml_pipelines/
│   │   ├── __init__.py
│   │   ├── yolo_training_pipeline.py      # Définition du pipeline
│   │   ├── run_yolo_pipeline_baseline.py  # Lanceur baseline
│   │   └── run_yolo_pipeline_grid.py      # Lanceur grid search
│   │
│   └── 📂 zenml_steps/
│       ├── __init__.py
│       ├── data_steps.py      # Step préparation données
│       ├── train_steps.py     # Step entraînement
│       └── eval_steps.py      # Step évaluation
│
└── 📂 tools/
    └── make_tiny_person_from_coco128.py   # Génération dataset
```

---

## 📸 Captures d'écran

### ZenML Pipeline DAG

![ZenML Pipeline DAG](docs/images/zenml_run_dag.png)

*Vue du pipeline avec les 3 steps : prepare → train → summarize*

### ZenML Pipeline Runs

![ZenML Pipeline Runs](docs/images/zenml_pipeline_runs.png)

*Liste des runs exécutés dans ZenML Server*

### MLflow Comparaison

![MLflow Comparison](docs/images/mlflow_comparison.png)

*Comparaison des 5 runs avec Parallel Coordinates Plot*

### MLflow Métriques

![MLflow Metrics](docs/images/mlflow_metrics.png)

*Tableau comparatif des métriques et paramètres*

---

## 🔍 Troubleshooting

### Problème : "ModuleNotFoundError: No module named 'mlflow'"

**Solution** : Le subprocess n'utilise pas le bon Python. Assurez-vous que `train_steps.py` utilise `sys.executable` :

```python
import sys
cmd = [sys.executable, "-m", "src.train_cv", ...]
```

### Problème : "INVALID_PARAMETER_VALUE: Invalid metric name"

**Solution** : MLflow n'accepte pas certains caractères. Normalisez les noms de métriques dans `train_cv.py` :

```python
metric_mapping = {
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50_95",
    ...
}
```

### Problème : Connexion ZenML échoue

**Solution** : Utilisez un Service Account avec API Key au lieu de OAuth :
1. Créez un Service Account dans ZenML Dashboard
2. Générez une API Key
3. Configurez les variables d'environnement

### Problème : Docker containers ne démarrent pas

**Solution** :
```bash
docker-compose down -v
docker-compose up -d
```

---

## 📚 Références

- [Documentation ZenML](https://docs.zenml.io/)
- [Documentation MLflow](https://mlflow.org/docs/latest/index.html)
- [Documentation Ultralytics YOLO](https://docs.ultralytics.com/)
- [MinIO Documentation](https://min.io/docs/minio/container/index.html)

---

## 👥 Auteurs

- **Étudiant** - Imen BEN OTHMEN BANANI
Sous la direction de Dr. Salah Gontara
---

## 📄 Licence

Ce projet est sous licence MIT - voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

<div align="center">
  
**⭐ Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile !**

</div>

