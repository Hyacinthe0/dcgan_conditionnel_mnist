# DCGAN conditionnel sur MNIST

## Objectif
Générer des images de chiffres manuscrits en choisissant le chiffre voulu (0 à 9). Le projet utilise un réseau antagoniste génératif convolutif (DCGAN) conditionnel, implémenté avec PyTorch.

## Principe
Deux réseaux s'entraînent l'un contre l'autre :
- le **générateur** crée des images à partir d'un bruit aléatoire et d'une classe ;
- le **discriminateur** cherche à distinguer les images réelles des images générées.

## Données
MNIST, ensemble d'entraînement de 60 000 images en niveaux de gris, redimensionnées en 32x32 et normalisées entre -1 et 1.

## Architecture

**Générateur**
- Entrée : bruit de dimension 100 et classe en one-hot (10)
- Convolutions transposées : 4x4x512 → 8x8x256 → 16x16x128 → 32x32x1
- BatchNorm et ReLU, activation Tanh en sortie

**Discriminateur**
- Entrée : image et 10 cartes indiquant la classe (11 canaux)
- Convolutions : 16x16x128 → 8x8x256 → 4x4x512 → 1
- LeakyReLU (0,2), BatchNorm, activation Sigmoid en sortie

## Entraînement
- Fonction de perte : entropie croisée binaire
- Optimiseur : Adam (taux 0,0002, betas 0,5 et 0,999)
- Taille de lot : 128
- Nombre d'époques : 50

## Évaluation
- Suivi des pertes des deux réseaux
- Score FID toutes les 5 époques sur 2048 images réelles et générées (plus il est bas, mieux c'est)
- Grille d'images générées toutes les 5 époques

## Utilisation
1. Ouvrir `dcgan_conditionnel_mnist.ipynb` dans Google Colab.
2. Activer le GPU.
3. Exécuter la cellule.

## Dépendances
torch, torchvision, numpy, scipy, matplotlib

## Auteur
Hyacinthe Tsele Beyala
