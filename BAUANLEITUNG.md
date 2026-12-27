# Bauanleitung: aufblasbare Kleidung aus Folie

Diese Anleitung gehört zu den Schnittmustern aus `airwear_pattern.py`. Sie ist aus
Simulation und Überlegung entstanden, **gebaut hat danach noch niemand**. Beginne deshalb
mit einem Probekissen und einer Anprobe aus billiger Folie.

## Das Prinzip

Jedes Kleidungsstück besteht aus **zwei gleich großen Hüllen**: einer inneren am Körper und
einer äußeren. Die Luft ist dazwischen. Verbunden sind die Hüllen nur an drei Stellen: an den
**Säumen**, an den **Schweißpunkten** und entlang der **Klettleiste**. An den Nähten sind sie
*nicht* miteinander verbunden. So entsteht eine einzige Luftkammer, und **ein Ventil reicht**.

![Schnittbilder](bauanleitung.svg)

## Alles doppelt zuschneiden

| Kleidungsstück | Teile im Schnitt | zuschneiden | davon innen / außen |
|---|---|---|---|
| Shorts, lange Hose | 4 | 8 | 4 / 4 |
| T-Shirt, Pullover, Anzug | 8 | 16 | 8 / 8 |
| Anzug mit Kapuze | 9 | 18 | 9 / 9 |

- Lege zwei Lagen Folie übereinander und schneide beide zusammen an der **roten Linie**. Die
  Zugabe von 1 cm ist darin enthalten.
- Der Schnitt zeigt jedes Teil **von außen gesehen**. Linke und rechte Teile sind schon
  gespiegelt vorhanden, du musst nichts wenden. „Links“ heißt: links beim Träger.
- Beschrifte jedes Teil sofort mit Namen und **I** (innen) oder **A** (außen).
- Hat die Folie nur eine schweißbare Seite, müssen sich diese Seiten in der Luftkammer
  ansehen. Nähte dann nicht überlappen, sondern Kante auf Kante legen und die schweißbaren
  Seiten aufeinander verschweißen.
- Übertrage alle Marken auf beide Lagen: gestrichelte Nahtlinien, Passmarken (A1, A2 …) und
  blaue Kreise. Das Ventil kommt **nur auf die Außenlage**.

**Maßstab prüfen:** Der Balken oben rechts im SVG muss gedruckt genau 10 cm lang sein. Die
DXF-Dateien sind in Millimetern.

## Material und Werkzeug

- **Folie:** beidseitig schweißbar, etwa 0,2 mm. Gut geeignet ist TPU-Folie oder
  TPU-beschichteter Stoff. Malerfolie (PE) taugt nur für die Anprobe.
- **Ventil:** Der Flansch muss aus **demselben Kunststoff** sein wie die Folie (TPU auf TPU,
  PVC auf PVC), sonst hält die Schweißung nicht.
- Bügeleisen, Siegelkolben oder Handsiegelgerät, Backpapier, ein glattes schmales Brett
- Metallstempel mit 24 mm Durchmesser für die Punkte
- Klettband 5 cm breit, Klebeband zum Fixieren, wasserfester Stift, Seifenwasser
- Durchsichtiger Schlauch für die Druckmessung (siehe unten)

PVC nur mit guter Lüftung schweißen und nie mit dem Laser schneiden, dabei entstehen giftige
Gase.

## Zuerst: das Probekissen

1. Zwei Stücke 30 × 30 cm zuschneiden, Ventil in eines davon einschweißen.
2. Vier Punkte im Abstand des Schnitts setzen (11 oder 14 cm), dann den Rand schließen.
3. Mit verschiedenen Temperaturen und Zeiten probieren. Richtig ist die Einstellung, bei der
   beim Aufreißen die Folie reißt und nicht die Schweißung.
4. Auf 3 kPa aufblasen und einen Tag liegen lassen. Danach auf 10 kPa gehen (1 m
   Wassersäule), unter einer Decke und mit Abstand zum Gesicht. Hält das Kissen, passt die
   Einstellung. So viel Reserve ist nötig, weil der Druck beim Hinsetzen stark steigt.

Ein Punkt trägt bei 3 kPa rund 30 N (11 cm Abstand) oder 50 N (14 cm Abstand), im Sitzen
mehr als das Doppelte.

## Schritt für Schritt

### 1. Ventil einsetzen

Das ist der erste Schritt, weil das Teil jetzt noch flach liegt.

- Nimm das **linke Vorderteil der Außenhülle**. Der orange Kreis hat 5 cm Durchmesser und
  zeigt den Platz für den Flansch. Dort liegen keine Naht und kein Punkt. Die Stelle knickt
  beim Sitzen nicht und du erreichst sie mit der Hand: bei Oberteilen und Anzügen an der
  Brust, bei Hosen außen auf dem Oberschenkel.
- Schneide in die Mitte ein Loch, **so groß wie der Ventilschaft**, nicht wie der Flansch.
- Stecke das Ventil **von innen** durch, sodass der Flansch in der Luftkammer liegt. Der
  Luftdruck presst ihn dann zusätzlich an die Folie.
- Verschweiße den Flansch rundum mindestens 8 mm breit. Prüfe mit Seifenwasser.
- Klebe auf die Innenfolie gegenüber ein Stück grobes Netz oder Schaumstoff, etwa 5 × 5 cm.
  Sonst saugt sich die Innenfolie beim Ablassen vor das Ventil.
- Nimm ein Ventil mit Rückschlagklappe und großer Öffnung zum Ablassen. Ist der Flansch
  größer als 5 cm, prüfe zuerst, ob er zwischen die Punkte passt.

### 2. Innenhülle und Außenhülle getrennt zusammensetzen

Zu jedem Schnitt gehört eine Datei `…_seams.csv`. Sie nennt für jede Naht die beiden Teile,
die Länge und die Zahl der Passmarken, schon in der richtigen Reihenfolge. **Gleiche
Buchstaben gehören aufeinander**: A1 auf A1, A2 auf A2.

1. Hintere Mitte (`centre back`)
2. Vordere Mitte (`centre front`), bei Klett **nur unterhalb der Leiste**
3. Schultern und Kapuzenseiten (`shoulder`)
4. Kapuzenstreifen (`hood strip`), bei der Mitte am Hinterkopf beginnen
5. Obere Ärmelnaht (`sleeve top`)
6. Ärmel an den Körper (`armhole`), solange alles noch flach liegt
7. Seiten (`side`) und untere Ärmelnaht (`sleeve below`) in einem Zug
8. Innenbeine (`inside leg`), von einem Saum durch den Schritt zum anderen

So geht eine Naht: Die Teile **2 cm überlappen**, bis die gestrichelten Linien aufeinander
liegen. An allen Passmarken fixieren, dann etwa 1 cm breit entlang der Linie schweißen.
Kleine Längenunterschiede zwischen zwei Marken gleichmäßig verteilen, nicht am Ende
abschneiden. An engen Kurven in kurzen Stücken arbeiten.

**Mach das zweimal, einmal für innen und einmal für außen.** Prüfe jede Naht mit
Seifenwasser oder gegen Licht. Später kommst du an die Innenseite nicht mehr heran.

### 3. Hüllen ineinanderstecken

Die Innenhülle in die Außenhülle stecken, vorn auf vorn und links auf links. Alle Nähte und
Passmarken liegen übereinander. Beide Hüllen sind gleich groß, es darf also nichts übrig
bleiben. Mit Klebeband an den Nähten und Säumen fixieren.

### 4. Klettleiste (nicht bei Shorts und Hose)

- Schweiße an beiden Vorderteilen Innen- und Außenhülle entlang der **blauen Linie**
  zusammen. Sie läuft neben der Leiste herunter und biegt **unten zur Mittelnaht ab**. Dieses
  kurze Stück ist wichtig, sonst strömt dort Luft in die Leiste.
- Dahinter bleiben zwei flache Lagen ohne Luft. Verschweiße auch ihre Außenkanten.
- **Flausch** auf die Innenseite der linken Leiste, **Haken** auf die Außenseite der rechten.
  Links liegt oben, die Leisten überlappen 6 cm.
- Am **unteren Ende des Schlitzes** treffen Mittelnaht und blaue Linie aufeinander. Das ist die
  wahrscheinlichste Leckstelle: innen und außen je einen runden Flicken (4 cm) aufschweißen.
- Klett kleben und an den Rändern flach nähen. Nähen darfst du nur in der luftfreien Leiste.

### 5. Oberen Rand schließen

Bund oder Kragen, bei der Kapuze den Rand der Gesichtsöffnung: Innen- und Außenhülle auf der
gestrichelten Linie rundum 1 cm breit verschweißen.

### 6. Schweißpunkte setzen

- **Lege immer ein Brett mit Backpapier in das Bein, den Ärmel oder den Rumpf.** Ohne Brett
  verschweißt du Vorder- und Rückseite miteinander.
- Von oben nach unten arbeiten und die Folien vor jedem Punkt glatt streichen.
- Kreise, die über einer Naht liegen, sind auf beiden Teilen angezeichnet. Es ist **ein**
  Punkt. Dort liegen vier Lagen, er braucht also mehr Zeit.
- Punkte ganz auskühlen lassen, bevor du sie bewegst.

### 7. Übrige Säume schließen

Beine, Ärmel und unteren Rand wie in Schritt 5. Erst jetzt ist die Kammer dicht.

Bei Shorts und Hose danach **vier Schlaufen für Hosenträger** auf den Saum setzen, vorn und
hinten je 10 cm neben der Mitte. Nur im luftfreien Rand nähen oder schweißen, mit einem
Stück Stoff oder Folie als Verstärkung. Ohne Hosenträger rutscht der Bund beim Hinsetzen
hinten bis auf den Sitz.

Der allgemeine Schnitt `shorts` bildet die ursprünglichen Airshorts nach und ist hinten
**nicht** erhöht. Zum Tragen besser einen Schnitt nach Maß erzeugen (`--height`, `--belly`),
dort ist der Bund hinten 22 cm höher als vorn.

Bei den Anzügen fehlt beim Sitzen Länge am Rücken: In der Simulation zieht der Anzug die
**Kapuze vom Kopf**, trotz tieferem Schritt. Vor dem Hinsetzen Kapuze absetzen und Luft
ablassen. Wer viel sitzt, nimmt besser Hose mit Hosenträgern und Oberteil.

### 8. Prüfen

1. Vorsichtig aufblasen, bis die Folie gerade glatt wird.
2. Nähte, Säume, Punkte und Ventil mit Seifenwasser abgehen und Lecks nachschweißen.
3. Auf 3 kPa bringen und über Nacht liegen lassen.
4. Erst danach anziehen, und zwar **ohne Luft**. Aufgeblasen wird am Körper.

## Druck messen

3 kPa sind **30 cm Wassersäule**. Ein durchsichtiger Schlauch, U-förmig aufgehängt und halb
mit Wasser gefüllt, genügt: Ein Ende ans Ventil, das andere bleibt offen. Steht das Wasser auf
einer Seite 30 cm höher als auf der anderen, sind es 3 kPa. Nie einen Kompressor benutzen, er
zerreißt die Folie in Sekunden.

Beim Hinsetzen wird Luft verdrängt und der Druck steigt: in der Simulation der Shorts von
3 auf rund 7 kPa. Setz dich beim ersten Mal nur mit
halbem Druck (15 cm Wassersäule) und langsam hin, und lies den Schlauch dabei ab.

## Sicherheit

- **Druck auf den Körper:** Wo die Innenfolie anliegt, drückt sie mit dem Luftdruck auf die
  Haut. 3 kPa sind etwa 22 mmHg, beim Sitzen werden es rund 55 mmHg. Das kann die Durchblutung
  behindern: nur kurz sitzen und sofort Luft ablassen, wenn etwas kribbelt, taub wird oder
  sich verfärbt. Bei Durchblutungsstörungen oder nach einer Thrombose vorher ärztlich fragen.
- **Nicht praller als 3 kPa** im Stehen. Bei 6 kPa steigt der Druck beim Sitzen auf 9 bis
  11 kPa, ohne dass die Kapuze besser hält.
- Die Kapuze darf Mund und Nase nie bedecken. Nie darin schlafen, nie ein Kind unbeaufsichtigt
  damit lassen.
- Folie lässt keinen Schweiß durch. Nur kurz tragen und bei Hitze gar nicht.
- Es ist keine Schwimmhilfe. Im Wasser kann die Kleidung dich mit dem Gesicht nach unten
  drehen.
- Abstand zu Feuer, Heizstrahlern und Zigaretten halten.
