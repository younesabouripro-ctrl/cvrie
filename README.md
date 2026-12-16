#  Cyvrie — Plateforme IA Médicale (CNN & NLP)

Une solution IA multimodale combinant de la **Vision par Ordinateur (CNN)** pour le diagnostic radiologique automatique de la pneumonie et du **Traitement du Langage Naturel (NLP / Clustering)** pour le tri et l'orientation intelligente des urgences.

---

##  Sommaire
- [Présentation du Projet](#-présentation-du-projet)
- [Architecture & Fonctionnalités](#-architecture--fonctionnalités)
  - [1. Diagnostic Radiologique (CNN)](#1-diagnostic-radiologique-cnn)
  - [2. Tri des Urgences (NLP & Clustering)](#2-tri-des-urgences-nlp--clustering)
- [Résultats & Performances](#-résultats--performances)
- [Architecture de Communication](#-architecture-de-communication)
- [Structure du Projet](#-structure-du-projet)
- [Installation & Utilisation](#-installation--utilisation)
- [Auteurs](#-auteurs)

---

## 🚀 Présentation du Projet

Le projet **Cyvrie** assiste les équipes médicales sur deux volets critiques :
1. **Accélérer le diagnostic** des pneumonies pédiatriques à partir de clichés radiologiques.
2. **Optimiser la prise en charge aux urgences** en catégorisant automatiquement les déclarations textuelles des patients.

L'ensemble des fonctionnalités est centralisé dans un dashboard interactif développé avec **Streamlit**.

---

## 🛠 Architecture & Fonctionnalités

### 1. Diagnostic Radiologique (CNN)
* **Jeu de données :** *Chest X-Ray Images (Pneumonia)* (5 863 images JPEG réparties en `train`, `val` et `test`).
* **Prétraitement :** Redimensionnement uniforme ($150 \times 150 \times 3$), normalisation ($1/255$) et gestion du déséquilibre des classes via *Class Weights*.
* **Architecture du Modèle V2 (Optimisé) :**
  * Extraction de caractéristiques : blocs de convolutions (`Conv2D`) et pooling (`MaxPooling2D`).
  * Régularisation : **Data Augmentation** (rotations, zooms, flips) et **Dropout (0.5)** pour éliminer le surapprentissage.
  * Classification : Couche dense avec activation **Sigmoïde** (classification binaire : `0 = Normal`, `1 = Pneumonie`).
* **Fonction de Perte & Optimiseur :** *Binary Crossentropy* et optimiseur *Adam*.

### 2. Tri des Urgences (NLP & Clustering)
* **Jeu de données :** Déclarations textuelles de patients en langage naturel (1 011 déclarations).
* **Prétraitement :** Nettoyage textuel, suppression des *stop-words* et vectorisation **TF-IDF** (1 000 caractéristiques).
* **Modélisation Non-Supervisée :** Algorithme **K-Means** ($K=8$ à $K=9$ clusters sélectionnés via le **Score de Silhouette**).
* **Application :** Inférence en temps réel attribuant chaque déclaration patient à une famille de pathologies.

---

## 📊 Résultats & Performances

### Évolution de la classification par Vision par Ordinateur (CNN)

| Métrique | Modèle Baseline (V1) | Modèle Amélioré (V2) | Impact / Analyse |
| :--- | :---: | :---: | :--- |
| **Train Accuracy** | 98.4 % | **92.2 %** | Élimination du surapprentissage (apprentissage par cœur) |
| **Test Accuracy** | 71.9 % | **88.1 %** | **+16.2 points** de gain sur données inédites |
| **Test Recall** | 99.5 % | **96.9 %** | Détection optimale des cas de pneumonie (priorité médicale) |

> **Note Médicale :** L'optimisation a privilégié un **Recall élevé** ($\approx 97\,\%$) afin de minimiser le taux de faux négatifs (patients malades déclarés sains), une situation critique en environnement clinique.

---

## 🔄 Architecture de Communication

L'application `app.py` orchestre la communication en temps réel entre l'interface utilisateur et les modules d'IA :

```text
                               ┌───────────────────────────┐
                               │   Utilisateur (Streamlit) │
                               └─────────────┬─────────────┘
                                             │
                      ┌──────────────────────┴──────────────────────┐
                      ▼                                             ▼
         [ Module Vision (CNN) ]                      [ Module NLP (Urgences) ]
                      │                                             │
   1. Upload d'une radiographie (JPEG)            1. Saisie de la déclaration du patient
                      │                                             │
   2. Prétraitement (150x150, rescale 1/255)       2. Vectorisation TF-IDF (1000 features)
                      │                                             │
   3. Inférence : `improved_cnn.keras`            3. Inférence : K-Means ($K=8$)
                      │                                             │
   4. Probabilité & Résultat (Normal/Pneumonia)   4. Attribution de la catégorie d'urgence
                      │                                             │
                      └──────────────────────┬──────────────────────┘
                                             ▼
                               ┌───────────────────────────┐
                               │     Affichage Temps Réel  │
                               └───────────────────────────┘