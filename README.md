# Legenden-Challenge

Ein satirisches 3D-Open-World-Spiel für Kevin: Wecker, Donaukraftwerke, Schladming, 38 Zentimeter Neusiedler See, Spritzerstandln und eine spontane Flugbuchung nach Ibiza.

## Starten

Die Sounds werden per `fetch` geladen, daher braucht es einen kleinen Webserver:

```sh
python3 -m http.server 8000
```

Dann `http://localhost:8000` öffnen. Three.js und die Schriften kommen aus dem Netz.

## Steuerung

| | PC | Handy |
|---|---|---|
| Lenken, gehen | WASD oder Pfeile | linker Daumen |
| Gas, Bremse | W, S | Gas, Bremse |
| Ein- und Aussteigen | E | Rein, Raus |
| Handbremse, Sprung beim Wingsurfen | Leertaste | Sprung |
| Hupe, Radio, Telefon | H, R, T | Hupe, Radio, Tel. |
| Karte und Einstellungen | M | Menü |

Lenkhilfe, Automatikgas und Lenkempfindlichkeit stehen im Menü.

## Missionen

1. Firmenauto um fünf
2. Abnahme in Ybbs
3. Dienstreise Deutschland
4. Afterwork in Schladming, Rennen gegen Guido
5. Homeoffice
6. 38 Zentimeter
7. Die Spritzer-Tour, mit Flugbuchung nach Ibiza am letzten Standl

## Spiele in den Kraftwerken

Bei jedem Besuch kommt ein anderes Spiel dran. Geht es schief, gibt es eine Katastrophe.

| Spiel | Wenn es schiefgeht |
|---|---|
| Schaltschrank verdrahten | Trafo explodiert, Kevin muss löschen |
| Turbine ans Netz bringen | Turbine fliegt durchs Dach |
| Hochwasser mit vier Wehrtoren | Wien steht unter Wasser |
| Kühlwasserrohre drehen | Krafthaus läuft voll |
| Abnahme mit Messwerten | Blackout in ganz Wien |

## Dateien

- `index.html`: das ganze Spiel (Three.js r147, ohne Build-Schritt)
- `tex/`: Texturen für Gelände, Straßen, Fassaden und Laub, selbst per Skript erzeugt
- `mesh/figur.json`: Kevin und alle anderen Figuren samt Kleidung, erzeugt mit `werkzeug/figuren.py`
- `snd/`: Stimmen, Geräusche und Musik, erzeugt mit ElevenLabs. `v.mp3` und `s.mp3` sind Sammeldateien, die Zeitmarken stehen in `TAB` in `index.html`.

## Grafik

Schatten, Umgebungsverdeckung und Lichthof laufen im Browser. Wird das Spiel zu langsam, schaltet es diese Effekte schrittweise ab. Am Handy startet es mit weniger Effekten.

Alles Satire. Wer trinkt, fährt nicht, auch nicht mit dem Radl. Kein offizielles Spiel der genannten Marken oder Unternehmen.
