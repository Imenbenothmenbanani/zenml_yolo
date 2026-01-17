# TP5 – Décision de promotion (Pipeline ZenML CV YOLO)

## 1. Contexte

- **Pipeline** : `yolo_training_pipeline`
- **Dataset** : `tiny_coco` (person only - 40 train / 10 val images)
- **Modèle de base** : YOLOv8n (nano) pré-entraîné sur COCO
- **Outils** : ZenML Server + MLflow + DVC + MinIO
- **Date d'exécution** : 30/11/2025
- **Environnement** : CPU (AMD Ryzen 7 5800H), Python 3.12.4

## 2. Runs de pipeline testés

| Run | epochs | imgsz | exp_name | mAP@50 | mAP@50-95 | precision | recall | Duration |
|-----|--------|-------|----------|--------|-----------|-----------|--------|----------|
| 1 | 3 | 320 | zenml_yolo_tiny_e3_320 | 0.277 | 0.202 | 0.009 | 0.742 | 16.8s |
| 2 | 5 | 320 | zenml_yolo_tiny_e5_320 | 0.292 | 0.220 | 0.008 | 0.677 | 25.3s |
| 3 | 3 | 416 | zenml_yolo_tiny_e3_416 | 0.299 | 0.252 | 0.008 | 0.742 | 23.0s |
| 4 | 5 | 416 | zenml_yolo_tiny_e5_416 | **0.346** | **0.285** | 0.008 | **0.806** | 38.4s |

*Baseline* : zenml_yolo_tiny_baseline (epochs=3, imgsz=320) → mAP@50 = 0.277

## 3. Analyse rapide

### Meilleur run (critère principal : mAP@50)
- **Run 4** : `zenml_yolo_tiny_e5_416` avec mAP@50 = **0.346** (+25% vs baseline)
- Second meilleur : `zenml_yolo_tiny_e3_416` avec mAP@50 = 0.299

### Impact des hyperparamètres

| Paramètre | Impact observé |
|-----------|----------------|
| **epochs 3→5** | +5-7% mAP@50 (amélioration modérée) |
| **imgsz 320→416** | +8-10% mAP@50 (amélioration significative) |
| **combiné** | +25% mAP@50 (effet cumulatif positif) |

### Compromis précision / rappel
- **Precision** très faible (~0.008) sur tous les runs → beaucoup de faux positifs
- **Recall** correct (0.68-0.81) → le modèle détecte la majorité des personnes
- Ce déséquilibre est attendu avec un dataset aussi petit (40 images)

### Stabilité / reproductibilité
- Seed fixé à 0 dans YOLO → résultats reproductibles
- Utilisation de `deterministic=True` dans la config
- ZenML cache les steps identiques → pas de recalcul inutile

### Observations sur les artefacts
- Les courbes de loss montrent une convergence normale
- Les matrices de confusion confirment le déséquilibre precision/recall
- Les images de validation montrent des détections correctes mais avec des boxes trop larges

## 4. Décision

### Modèle proposé pour Staging
- **Run 4** : `zenml_yolo_tiny_e5_416` (epochs=5, imgsz=416)
- **Chemin du modèle** : `runs/train/zenml_yolo_tiny_e5_416/weights/best.pt`

### Justification

| Critère | Évaluation | Commentaire |
|---------|------------|-------------|
| **Performance** | ⭐⭐⭐⭐ | Meilleur mAP@50 (0.346) et recall (0.806) |
| **Temps d'entraînement** | ⭐⭐⭐ | 38.4s - acceptable pour ce volume de données |
| **Coût GPU** | ⭐⭐⭐⭐⭐ | Fonctionne sur CPU (pas de GPU requis) |
| **Généralisabilité** | ⭐⭐ | Dataset trop petit pour garantir la robustesse |

### Risques identifiés
1. **Dataset limité** : 40 images d'entraînement insuffisantes pour production
2. **Precision faible** : Beaucoup de faux positifs à filtrer post-traitement
3. **Overfitting possible** : Le modèle pourrait sur-apprendre le dataset tiny

### Recommandations pour la production
- Augmenter le dataset à minimum 1000 images annotées
- Ajouter de la data augmentation plus agressive
- Valider sur un dataset de test indépendant
- Implémenter un seuil de confiance plus élevé (>0.5) pour filtrer les FP

## 5. Rôle du pipeline ZenML (réflexion courte)

### Intérêt d'avoir structuré le flux en steps + pipeline

1. **Modularité** : Chaque step est indépendant et testable
   - `prepare_tiny_coco_dataset` → Préparation données
   - `train_yolo_tiny` → Entraînement
   - `summarize_yolo_experiment` → Évaluation

2. **Cache intelligent** : ZenML réutilise les outputs identiques
   - Le dataset n'est préparé qu'une seule fois
   - Gain de temps significatif sur les grid searches

3. **Traçabilité** : Chaque run est enregistré avec :
   - Paramètres d'entrée
   - Métriques de sortie
   - Artefacts produits
   - Metadata (auteur, timestamp, durée)

### Ce que ZenML apporte par rapport au script brut (TP4)

| Aspect | TP4 (Script brut) | TP5 (ZenML Pipeline) |
|--------|-------------------|----------------------|
| **Reproductibilité** | Manuelle | Automatique (versioning) |
| **Orchestration** | Aucune | Pipeline DAG |
| **Tracking** | MLflow seulement | MLflow + ZenML metadata |
| **Collaboration** | Difficile | Service accounts, API |
| **Visualisation** | MLflow UI | MLflow + ZenML Dashboard |
| **Scalabilité** | Limitée | Kubernetes-ready |

### Idées pour une future intégration CI/CD/CT avec GitLab CI

```yaml
# .gitlab-ci.yml (exemple)
stages:
  - test
  - train
  - evaluate
  - deploy

train-pipeline:
  stage: train
  script:
    - zenml connect $ZENML_SERVER_URL
    - python -m src.zenml_pipelines.run_yolo_pipeline_grid
  artifacts:
    paths:
      - runs/train/*/weights/best.pt
  only:
    - main

evaluate:
  stage: evaluate
  script:
    - python scripts/compare_runs.py
    - python scripts/promote_model.py --threshold 0.35
  needs: [train-pipeline]

deploy-staging:
  stage: deploy
  script:
    - mlflow models serve -m runs:/best/model -p 8000
  when: manual
  only:
    - main
```

**Améliorations possibles :**
1. **Continuous Training (CT)** : Déclencher le pipeline sur push de nouvelles données
2. **Model Registry** : Utiliser MLflow Model Registry pour gérer staging/production
3. **A/B Testing** : Déployer plusieurs versions et comparer en production
4. **Monitoring** : Intégrer des métriques de performance post-déploiement

---

## 6. Conclusion

Le pipeline ZenML a permis de :
- ✅ Structurer l'expérimentation de manière reproductible
- ✅ Comparer efficacement 4 configurations d'hyperparamètres
- ✅ Identifier le meilleur modèle (`e5_416`) avec une amélioration de 25%
- ✅ Documenter automatiquement les résultats via MLflow

**Décision finale** : Le modèle `zenml_yolo_tiny_e5_416` est **approuvé pour Staging** avec les réserves mentionnées concernant la taille du dataset.

---

*Rapport généré le 30/11/2025 - TP5 MLOps*
