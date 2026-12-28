# Detekcija feromagnetnih čestica na mikroskopskim slikama

Projekat iz predmeta Softver industrijskih sistema. Program za svaku sliku
pronalazi čestice i upisuje njihove orijentisane okvire i površine u CSV.
Koristi samo klasičnu obradu slike: nema treniranja, nema unaprijed obučenih
modela, a `detect.py` nigdje ne čita anotacije.

## Pokretanje

Potreban je Python 3.10 ili noviji.

```
pip install -r requirements.txt
python detect.py images/ predictions/ --viz pred_viz/
python grade.py gt/ predictions/
```

- `images/` sadrži originalne slike. Izlaz za `V1.jpg` je `predictions/V1.csv`.
- `--viz` je opciono i crta pronađene okvire preko slika.
- Slike moraju biti u originalnoj rezoluciji (oko 2880 px širine), jer su
  koordinate u CSV fajlovima u pikselima te slike.

## Postupak

1. **Priprema.** Gausovo zamućenje potiskuje šum i ogrebotine od poliranja.
   Svjetlina se računa uglavnom iz crvenog kanala, u kojem se čestice najviše
   razlikuju od sive izolacije.
2. **Prag.** Globalni Otsu prag, blago korigovan lokalnim prosjekom zbog
   neravnomjernog osvjetljenja.
3. **Pukotine.** Morfološko zatvaranje procjenjuje svjetlinu bez tamnih linija.
   Pikseli bar 20% tamniji od te procjene tretiraju se kao pukotina. Tako se
   nalaze i pukotine koje su svjetlije od globalnog praga.
4. **Razdvajanje.** Watershed nad transformacijom rastojanja namjerno daje
   previše regiona. Susjedni regioni se zatim spajaju ako je veza među njima
   široka i ako granica nije tamnija od unutrašnjosti.
5. **Mjerenje.** Za svaki region računa se broj piksela i pravougaonik
   najmanje površine (`cv2.minAreaRect`), sa uglom duže strane u [0, 180).

Svi parametri su u klasi `Params` u `detect.py` i isti su za sve slike.
Vrijednosti su birane ručno, poređenjem nekoliko varijanti na ovih šest slika,
pa rezultat na novim slikama može biti nešto drugačiji.

## Rezultat

Izlazni CSV fajlovi su u folderu `predictions/`, a slike sa ucrtanim okvirima u
`pred_viz/`. Rezultat skripte `grade.py` nad datim anotacijama:

| Slika | Čestica (detektor) | Čestica (anotacije) | mean_f1 |
|---|---|---|---|
| V1 | 1008 | 737 | 0.7380 |
| V2 | 1112 | 913 | 0.7861 |
| V3 | 603 | 463 | 0.5290 |
| V4 | 898 | 858 | 0.7832 |
| V5 | 511 | 399 | 0.6181 |
| V6 | 663 | 558 | 0.7865 |
| **Prosjek** | | | **0.7068** |

## Ograničenja

Najviše grešaka nastaje na gusto spojenim česticama (V3 i V5), gdje pukotina
nije vidljiva: dvije čestice se spoje u jednu ili se jedna podijeli.
