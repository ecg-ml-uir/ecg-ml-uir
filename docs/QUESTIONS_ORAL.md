# Préparation de l'oral

## Signal et segmentation
- Pourquoi 0,5–40 Hz ? Réduire la dérive respiratoire et les perturbations rapides, avec un compromis en faveur de la morphologie du QRS. Ce choix ne garantit pas la conservation de toutes les informations diagnostiques.
- Pourquoi deux médianes (200 et 600 ms) ? Estimer une dérive lente sans prendre les pics du QRS comme ligne de base. Un filtre passe-haut est une alternative à comparer.
- Pourquoi `sosfiltfilt` ? Filtrage aller-retour, phase nulle hors ligne, mais pas utilisable tel quel en temps réel.
- Pourquoi normaliser ? Les amplitudes varient entre enregistrements et patients ; z-score divise par l'écart-type, min-max par l'étendue. La morphologie en unités physiques nécessite de conserver le signal filtré non normalisé.
- Pourquoi fenêtre asymétrique −250/+450 ms ? Alignement sur R, mais pas centrage géométrique. On réserve plus de temps après R pour la repolarisation. La longueur fixe peut recouvrir un autre battement si le rythme est rapide.
- Pourquoi RR ? Les anomalies supraventriculaires peuvent surtout modifier le moment du battement ; les V/F modifient souvent la forme. Les RR relatifs réduisent la dépendance au rythme de base du patient.

## Représentation du signal
- Fourier : passage du temps aux fréquences, sans localisation temporelle. Welch moyenne les périodogrammes pour réduire la variance de l'estimation spectrale.
- STFT : une matrice temps-fréquence grâce aux fenêtres glissantes. Les quatre variables en résument les rapports d'énergie et la variation dans le temps.
- DWT : coefficients d'approximation et de détail par niveaux, représentation multirésolution compacte. CWT : coefficients pour chaque échelle et instant, plus redondants et coûteux. Leur complémentarité est une hypothèse à vérifier par ablation.
- Une feature est un scalaire par battement ; elle condense une mesure interprétable ou statistique. La sortie d'une transformée n'est pas directement un vecteur de 37 features : on en calcule des résumés.
- Quelles variables redondantes ? Trois ratios partageant le même dénominateur somment à un ; les énergies et variances peuvent être liées. La corrélation élevée ne prouve pas que deux variables apportent exactement la même information au classifieur.

## Modèles et validation
- Pourquoi cinq modèles ? Familles complémentaires : frontière linéaire (logreg), voisinage (KNN), marge non linéaire (SVM RBF), arbres en parallèle (RF), arbres séquentiels correctifs (XGB).
- Pourquoi retirer l'ancienne référence non apprenante ? Prédire systématiquement la classe majoritaire ne mesure pas la contribution de la représentation du signal. On conserve une référence supervisée simple pour comparer les modèles apprenants.
- Pourquoi la régression logistique comme référence ? Elle apprend, donne une probabilité conditionnelle et offre une frontière simple interprétable dans l'espace standardisé.
- Déséquilibre : pondérer les erreurs des classes rares. SMOTE peut créer des interpolations peu plausibles entre battements ; il doit rester à l'intérieur des plis d'entraînement et être comparé, non imposé.
- DS1/DS2 : séparation historique de de Chazal, conservée pour comparer les travaux. Le record 202 partage le patient de 201, donc test strict retirant 202. Un split aléatoire par battement contamine les ensembles avec des patients communs.
- Pas de validation fixe : cinq plis par patient dans DS1 permettent validation et apprentissage sur des groupes distincts ; DS2 est séparé. Chaque patient est validé une fois. Cinq plis est un compromis, pas une valeur théoriquement optimale.
- F1 = 2PR/(P+R), pour la classe anormale. Il combine rappel et précision, contrairement à une accuracy dominée par N.
- Écart-type : dispersion des F1 par pli autour de leur moyenne. Il ne mesure pas significativité, ni intervalle de confiance. Compter les anomalies par pli et regarder les performances par patient explique certaines variations. Les F1 positifs pour des patients sans anomalie sont non interprétables.
- Comment améliorer la stabilité ? Comparer les mêmes plis, des groupes stratifiés, les features relatives et les familles ; obtenir plus de patients indépendants. Ne pas sélectionner rétrospectivement selon DS2.

## Réduction de dimension
- Extraction : ACP construit des variables composites ; sélection conserve des variables originales.
- ACP : centrer/réduire, covariance, vecteurs propres, projection. Utilité prédictive et variance sont différentes. Retenir k sur DS1 suivant F1, garde-fous S/V/F et précision, stabilité, puis dimension.
- Comparer ANOVA, MI, RFE et RF : les critères mesurent des aspects distincts (séparation moyenne, dépendance, contribution conditionnelle, réduction d'impureté). Les choix peuvent être instables sur un petit nombre de patients.

## Questions à valider avec l'encadrant
1. La régression logistique convient-elle comme baseline ?
2. Valider la règle de sélection multicritère et la tolérance (0,05 absolu sur garde-fous et 0,01 sur F1 moyen).
3. Faut-il privilégier la simplicité des 32 variables non redondantes malgré l'incertitude sur la stabilité ?
4. Accepte-t-on un protocole DS1 GroupKFold accompagné d'une analyse stratifiée groupée ?
5. Comment pondérer rappel S, V et F, au-delà du F1 global ?
6. Pour le prototype 3, définir une évaluation des pics R, une correspondance bijective annotations/pics et une tolérance temporelle avant de tester.
7. Est-il possible d'obtenir un nouveau jeu externe indépendant, puisque DS2 a déjà été consulté ?

## Finalisation (22 décembre 2026)

- **INCART ?** Test réalisé sur les 75 ECG, 32 patients. Modèle XGBoost 37 variables, entraîné uniquement sur DS1, puis II rééchantillonnée à 360 Hz. F1 événementiel 0,801, rappel 0,917, précision 0,710. IC 95 % F1 [0,689 ; 0,883] par bootstrap patient. Le niveau de performance peut varier car les cohortes diffèrent.
- **Évaluation complète ?** Sur DS2 strict, F1 0,632 si l'on ignore les pics manqués/non appariés ; F1 0,617 en comptant les événements. Les détections non appariées étiquetées anormales sont des FP et les anomalies manquées des FN.
- **Justification du seuil 15 % ?** Une heuristique de rythme dominant, pas un seuil clinique. Le seuil 25 % / eps ×1 atteint 0,455 de F1 moyen DS1 face à 0,399 pour 15 % / eps ×1 ; dispersion élevée, pas de nouveau choix sur DS2/INCART.
- **Démo sans annotations ?** Oui, le modèle sauvegardé traite un record .hea/.dat sans .atr ou un signal CSV via Streamlit. Traitement hors ligne (RR futur, normalisation globale), non clinique.
- **Pourquoi pas PCA pour INCART ?** Le F1 DS2 strict historique de 0,764 est un résultat de test, pas un critère de sélection ; sur DS1 le XGB PCA a un F1 moyen inférieur à XGB sans PCA.
