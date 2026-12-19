# Fiches scientifiques — soutenance ECG (révision)

Les fiches décrivent les paramètres du code et les hypothèses à vérifier. Aucune équivalence clinique n'est revendiquée.

## 1. Fourier / DFT / FFT

**Entrée** : n échantillons x[j], fs=360 Hz. La DFT calcule X[k]=Σ_{j=0}^{n−1} x[j] exp(−2πijk/n). Les parties réelle et imaginaire donnent amplitude |X[k]| et phase arg(X[k]). k correspond à f_k=k fs/n ; fréquences négatives pour k>n/2. Nyquist : fs/2=180 Hz ; fréquence au-delà peut se replier si pas d'antirepliement. Pour n=252, grille 1,429 Hz (la résolution effective dépend aussi du fenêtrage). FFT calcule la DFT en O(n log n) plutôt que O(n²). Exemple x=[1,0,−1,0] : X=[0,2,0,2], oscillation à fs/4. Un spectre global n'indique pas à quel instant une fréquence apparaît. Dans notre code Fourier intervient dans Welch et STFT et dans l'implémentation FFT de la CWT, pas comme un vecteur supplémentaire. QRS étroit implique souvent un contenu fréquentiel plus étendu ; V large peut avoir davantage d'énergie basse. Ce n'est pas une règle diagnostique.

## 2. Welch — estimation spectrale

Sur un battement u en mV, segments de L=min(128,n) et recouvrement L/2 (Hann et retrait de la moyenne par défaut). À 360 Hz : L=128 ≈356 ms, saut 64 ≈178 ms, 2 segments complets sur 252. Pour chaque segment m,
I_m[k]=|Σ w[j](u_m[j]−moyenne(u_m)) exp(−2πijk/L)|²/(fs Σ w[j]²). La DSP unilatérale double les bins intérieurs (pas DC/Nyquist). P[k]=moyenne_m I_m[k]. Unité mV²/Hz ; grille 360/128=2,8125 Hz. Moyennage réduit la variance d'estimation mais seulement deux fenêtres ici : effet limité et résolution moins fine que la DFT totale. Fenêtre réduit fuite spectrale mais élargit les pics. Exemple : deux périodogrammes à 10 Hz de 2 et 4 donnent DSP 3. On garde 3 fractions de puissance (0,5–8,8–20,20–40 Hz), centroïde Σ fP/ΣP et entropie normalisée −Σp log2(p)/log2(K). Les bandes sont hypothèses de représentation, pas frontières physiologiques validées. La coupure haute limite le bruit au-delà de 40 Hz, mais elle n'est pas verticale. Voir `extract_frequency_features`.

## 3. STFT — localisation temporelle de Fourier

Z[k,m]=Σ u[j+mH] w[j] exp(−2πikj/L), avec normalisation d'amplitude selon SciPy. L=96 (267 ms), chevauchement 72 (75 %), H=24 (66,7 ms), pas fréquentiel 3,75 Hz. Sans padding et sans extension : 49 bins unilatéraux × 7 trames sur 252 points ; matrice complexe, spectrogramme |Z|². Exemple : si deux trames ont énergie 1,3, moyenne 2 et std population 1, CV=0,5. Pour chaque battement on conserve les trois ratios de somme d'énergie par bande, et le CV des sommes d'énergie par trame. Les ratios agrègent le temps et peuvent être redondants avec Welch ; le CV garde une information de localisation indirecte. Un signal peut avoir le même spectre global mais des événements distribués différemment dans le temps. Les fenêtres longues améliorent la grille de fréquence mais dégradent la localisation temporelle. 7 trames seulement : tester la robustesse. Code `extract_stft_features`.

## 4. DWT — ondelettes discrètes

a_0=u. À chaque niveau : a_j[k]=Σ h[l] a_(j−1)[2k−l] ; d_j[k]=Σ g[l] a_(j−1)[2k−l], h/g filtres d'analyse passe-bas/haut. Sous-échantillonnage par deux, analyse multi-résolution. Daubechies-4 : ondelette orthogonale, filtre de longueur 8, quatre moments nuls, localisation des transitoires ; choix initial heuristique, comparer d'autres ondelettes si besoin. Quatre niveaux sur 252 points : max théorique PyWavelets floor(log2(252/(8−1)))=5. Bandes dyadiques idéales à 360 Hz : A4 0–11,25 ; D4 11,25–22,5 ; D3 22,5–45 ; D2 45–90 ; D1 90–180. Les filtres réels se chevauchent, extension symétrique aux bords. Sortie wavedec : vecteurs de longueurs différentes A4,D4,D3,D2,D1. Exemple énergies [3,1,1,0] => [0,6;0,2;0,2;0]. Les ratios A4 à D2 sont normalisés par leur somme (D1 exclu) : dépendance linéaire exacte ; D2 est essentiellement au-delà du passe-bande. Justifier empirique, pas présumer. Code `extract_dwt_features`.

## 5. CWT — ondelettes continues

W(a,b)=1/sqrt(a) ∫u(t) ψ*((t−b)/a) dt. a>0 dilate/comprime, b translate. Morlet réelle (morl) : oscillation cosinus sous enveloppe gaussienne, sensible aux oscillations localisées. Pseudo-fréquence f≈f_c fs/a, f_c donné par PyWavelets. Échelles choisies pour 16 fréquences [3,4,5,6,7,8,10,12,15,18,20,24,28,32,36,40] Hz ; pas irrégulier ; pour 10 vs 20 Hz l'échelle est deux fois plus grande. Sur un battement, W est 16×252 ; scalogramme |W|². Grande échelle = meilleure localisation fréquentielle, moins bonne localisation temporelle ; effets de bord importants notamment à 3 Hz sur 0,7 s. Les trois ratios de moyennes temporelles par échelle et le CV des moyennes par instant sont résumés en quatre scalaires. L'échantillonnage des échelles n'est pas une intégration uniforme en Hz, ni de l'énergie physique. Code `extract_cwt_features`. Temps plus élevé que Welch/STFT, complémentarité à tester par ablation.

## 6. SVM RBF

Pour y_i∈{−1,+1}, minimiser 1/2 ||w||²+C Σξ_i, contraintes y_i(w·φ(x_i)+b)≥1−ξ_i, ξ_i≥0. Marge 2/||w||, C équilibre marge/erreurs ; pondération des classes modifie le coût des ξ par classe. Dual : décision f(x)=Σ α_i y_i K(x_i,x)+b, seuls α_i>0 (vecteurs de support). RBF K=exp(−γ||x−x'||²) ; gamma grand = influence locale, risque surapprentissage ; gamma petit = frontière lissée. Exemple γ=1, distance 1 => K≈0,368 ; distance 0 => 1. Code SVC C=1, gamma='scale'=1/(p Var(X)), kernel='rbf', pas de probabilités calibrées, décision seuil **0** (pas 0,5). Sous-échantillon stratifié train 20 000 maximum pour coût ; même règle dans chaque pli. Pipeline imputation et standardisation, puis réduction éventuelle, puis SVM. Complexité de l'optimisation dépend fortement de n.

## 7. ACP

Matrice n×p : imputer médiane du train, standardiser z_ij=(x_ij−μ_j)/σ_j du train, puis centrer. Covariance C=ZᵀZ/(n−1) ; C v_j=λ_j v_j, v unitaires orthogonaux ordonnés par λ décroissant. Projection T=Z V_k ; λ_j/Σλ = part de variance, cumul = somme des parts. Reconstruction Ẑ=T V_kᵀ, perte quadratique moyenne liée aux λ omises. Exemple C=[[2,1],[1,2]], λ=3,1 ; v1=(1,1)/√2, v2=(1,−1)/√2, 75 % avec PC1. Scikit-learn utilise SVD ou méthode équivalente ; centrage automatique mais pas standardisation. Sans z-score une variable de grande unité domine. PCA non supervisée, pas de labels dans le calcul des directions. Une faible variance peut porter une information discriminante (rythme prématuré). Sélection de k via CV DS1 avec garde-fous précision/recall par classe, non seulement variance. Projection descriptive sur tout DS1 séparée de PCA ajustée par pli. Code `src/reduction.py`, `revision.py --phase p2`.

## 8. Sélection de variables

| Méthode | Mathématiques / fonctionnement | Type | Exemple / limite |
|---|---|---|---|
| ANOVA | F=(SS_inter/(g−1))/(SS_intra/(n−g)), g=2 ; top k | filter supervisé | si séparation moyenne forte et variance faible, F grand ; interactions non vues |
| MI | I(X;Y)=E log[p(x,y)/(p(x)p(y))], estimée par voisins sklearn | filter supervisé | indépendant => I=0 ; non linéaire possible, estimation bruitée |
| RFE | fit logreg équilibrée, retirer les plus faibles | wrapper supervisé | coefficients standardisés ; step=2 ; coûteux et instable si corrélations |
| RF importance | somme pondérée des réductions d'impureté Gini 1−Σp_c² dans les arbres | embedded supervisé | split pur réduit Gini ; bias pour variables nombreuses valeurs, partage d'importance corrélées |
| Physiologie | liste a priori RR relatifs + QRS | connaissance du domaine | interprétable, non ajustée aux labels, peut manquer une information |

Dans `make_reducer` : RF 150 arbres, feuilles min 5 ; MI seed 42 ; RFE logreg max_iter 2000. Tous les sélecteurs automatiques sont ajustés dans chaque pli. Fréquence de sélection = nombre de plis retenant une variable / nombre de plis ; une stabilité faible n'implique pas nécessairement une faible utilité si variables interchangeables.

## 9. Autres modèles et métriques

Logreg : p=σ(wᵀz+b), minimisation log-loss pondérée + pénalité L2 (C=1 ; max_iter=5000). Baseline supervisée proposée, à confirmer. KNN : 5 voisins, vote pondéré par distance ; sensible à l'échelle, ne gère pas class_weight dans l'implémentation actuelle. RF : 300 arbres, feuilles min 2 ; bootstrap et sous-ensembles de variables, vote/probabilité moyenne ; poids balanced_subsample. XGBoost : additive F_t=F_(t−1)+η f_t, optimisation gradient/hessien log-loss avec régularisation ; 400 arbres profondeur 6, η=0,1, subsample et colsample 0,8, poids N/anormal calculé train. Les hyperparamètres restent ceux validés du P1, non réoptimisés sur DS2. SMOTE synthétise des exemples interpolés uniquement train ; risque de mélanger morphologies/patients, à comparer aux poids.
F1=2TP/(2TP+FP+FN) favorise le compromis entre rappel et précision ; accuracy=(TP+TN)/total peu informative si N domine ; spécificité TN/(TN+FP) ; balanced accuracy=(recall+spécificité)/2 ; AUC ROC sur score continu. F1 global OOF != moyenne simple des F1 des plis. Écart-type population sqrt(Σ(F1_i−m)^2/K) décrit dispersion, pas intervalle de confiance ni test de significativité. Pour un patient sans anomalies recall/F1 ne décrivent pas la détection positive ; consulter effectif et spécificité. Un test groupé par patient (bootstrap apparié des patients sur prédictions OOF, ou permutation de différences par patient) peut fournir une analyse exploratoire ; dépendance entre entraînements des plis, faible n et multiplicité limitent les inférences. Pas de conclusion statistique fondée sur le chevauchement des barres.

## 10. Prototype 3 — préparation, pas d'implémentation revendiquée

Pan–Tompkins : filtrage QRS (bande et coefficients adaptés au fs), dérivation approchée d[n]=(x[n]−x[n−1])/Δt pour accentuer les transitions ; carré d² rend le signal positif et accentue les fortes pentes ; moyenne glissante I[n]=(1/L)Σ d²[n−j] estime activité sur durée QRS (ex. 150 ms =54 points à 360 Hz). Seuil adaptatif à partir d'estimations de pics signal/bruit, période réfractaire et recherche des battements manqués ; localisation du sommet sur le signal filtré avec correction du délai. Exemple d=[0,2,−2,0] => d²=[0,4,4,0] ; fenêtre 2 au centre donne 4. C'est un exemple pédagogique, pas l'implémentation exacte originale à 200 Hz. Comparer NeuroKit2 à un détecteur implémenté, appariement 1:1 des pics à une tolérance fixée a priori, sensibilité et précision de détection, erreurs temporelles, conséquences sur RR/segmentation. Clustering K-means (min Σ||x−centroïde||²), CAH (dendrogramme), DBSCAN (voisinage dense + bruit) : ajuster sur DS1 sans annotations, comparer aux experts sans utiliser DS2 pour orienter les clusters, distinguer appariement/évaluation et pseudo-labels, rapporter ARI/NMI et classification. Ne pas confondre cluster avec catégorie médicale.

## Références

- [MIT-BIH Arrhythmia Database, PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- [SciPy, Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)
- [SciPy, STFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.stft.html)
- [PyWavelets, CWT](https://pywavelets.readthedocs.io/en/latest/ref/cwt.html)
- [PyWavelets, DWT](https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html)
- [Scikit-learn, PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [Scikit-learn, SVM](https://scikit-learn.org/stable/modules/svm.html)
- [Pan & Tompkins (1985), A Real-Time QRS Detection Algorithm](https://doi.org/10.1109/TBME.1985.325532)
