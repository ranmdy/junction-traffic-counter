raw/pie-ix-sherbrooke.webm

"Intersection Pie-IX-Sherbrooke.webm", Wikimedia Commons, by User:Thomas1313, CC BY-SA 4.0.
https://commons.wikimedia.org/wiki/File:Intersection_Pie-IX-Sherbrooke.webm
Recorded 2017-07-09 around 14:19, Montreal (boulevard Pie-IX at rue Sherbrooke). 1920x1080, VP8, 29.97 fps, 60.6 s. Daytime, clear weather, handheld camera at street level on one corner (it pans about 450 px early on, see notes/errors.md).

The video is committed here (about 78 MB, under GitHub's 100 MB limit). If it ever has to come out, this gets it back:
curl -L -o data/raw/pie-ix-sherbrooke.webm "https://upload.wikimedia.org/wikipedia/commons/1/18/Intersection_Pie-IX-Sherbrooke.webm"

Any derived video (the annotated output) has to keep the CC BY-SA 4.0 attribution.

montreal_count_pie-ix_sherbrooke_2017-02-21.csv

The rows for "Pie-IX / Sherbrooke" (Id_Intersection 798) pulled out of the City of Montreal open dataset "Comptages des véhicules, cyclistes et piétons aux intersections munies de feux de circulation", file 2017-2019, CC BY 4.0.
https://donnees.montreal.ca/dataset/comptage-vehicules-pietons
It's a turning-movement count from 21 Feb 2017 in 15-min bins, with NBLT/NBT/NBRT... columns per class (Autos, Bus, Camions, Pietons). Only the 08:00-09:00, 12:00-13:00 and 16:00-17:00 periods are filled in, and everything else is zero. I only use it as a sanity check on how busy the junction is. It's a different day and season from the video, so it isn't ground truth for the clip.
