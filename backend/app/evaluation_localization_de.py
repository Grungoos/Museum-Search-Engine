from __future__ import annotations

from typing import TypedDict


class LocalizedEvaluationTask(TypedDict):
    information_need: str
    relevance_criteria: dict[str, str]


def _task(information_need: str, level_3: str, level_2: str, level_1: str, level_0: str) -> LocalizedEvaluationTask:
    return {
        "information_need": information_need,
        "relevance_criteria": {"3": level_3, "2": level_2, "1": level_1, "0": level_0},
    }


# Reine, statische Darstellungsschicht. Die eingefrorenen Kataloge und die in
# SQLite gespeicherten Aufgaben bleiben unverändert. Schlüssel sind die task_id
# der Auswertung.
EVALUATION_LOCALIZATION_DE: dict[str, LocalizedEvaluationTask] = {
    "text_Q01": _task(
        "Finde Bilder, deren primärer visueller Zweck die Darstellung einer identifizierbaren oder individuell dargestellten Person ist.",
        "Eine klare Porträtdarstellung, bei der eine einzelne Person oder ein Porträtsubjekt den primären visuellen Fokus bildet.",
        "Eine porträtartige Darstellung, Büste, ein Gruppenporträt oder Ganzkörperbild, bei dem die Porträtfunktion klar, aber weniger ausschließlich ist.",
        "Eine Person ist sichtbar, doch das Bild zeigt primär eine erzählerische Szene, Handlung oder ein anderes Motiv statt eines Porträts.",
        "Kein visuell erkennbares Porträtsubjekt.",
    ),
    "text_Q02": _task(
        "Finde Bilder mit einer visuell erkennbaren erwachsenen weiblichen Person oder Figur.",
        "Eine klar erkennbare Frau ist das primäre oder dominante Motiv.",
        "Eine oder mehrere klar erkennbare Frauen sind vorhanden, bilden aber nicht das einzige oder dominante Motiv.",
        "Eine möglicherweise weibliche oder feminin dargestellte Figur ist vorhanden, die Zuordnung ist jedoch unsicher oder visuell schwach.",
        "Keine visuell erkennbare Frau.",
    ),
    "text_Q03": _task(
        "Finde Bilder mit einem visuell erkennbaren Pferd.",
        "Ein Pferd ist klar sichtbar und bildet ein primäres Bildmotiv.",
        "Ein Pferd ist klar sichtbar, aber innerhalb einer größeren Szene nur sekundär.",
        "Eine pferdeartige Form ist angedeutet, die Zuordnung jedoch unsicher oder stark fragmentarisch.",
        "Kein Pferd ist sichtbar.",
    ),
    "text_Q04": _task(
        "Finde Bilder mit einem Gefäß oder einem behälterförmigen Objekt.",
        "Ein Gefäß wie Vase, Krug, Schale, Tasse, Amphore oder ein vergleichbarer Behälter ist das primäre Objekt.",
        "Ein Gefäß ist klar vorhanden, aber sekundär oder zusammen mit mehreren Objekten dargestellt.",
        "Eine behälterartige Form ist sichtbar, ihre Funktion als Gefäß bleibt jedoch unsicher.",
        "Kein Gefäß ist sichtbar.",
    ),
    "text_Q05": _task(
        "Finde Bilder, in denen eine natürliche oder kultivierte Landschaft den visuellen Hauptschauplatz bildet.",
        "Die Landschaft ist das primäre Motiv des Bildes.",
        "Eine klar erkennbare Landschaft bildet einen wesentlichen Schauplatz, teilt die Aufmerksamkeit jedoch mit Figuren, Architektur oder Handlung.",
        "Nur ein kleiner oder schwach ausgeprägter Landschaftshintergrund ist sichtbar.",
        "Keine bedeutsame Landschaft ist sichtbar.",
    ),
    "text_Q06": _task(
        "Finde Bilder, die einen geschlossenen architektonischen Innenraum darstellen.",
        "Ein klar erkennbarer Innenraum ist der primäre Schauplatz.",
        "Ein erkennbarer Innenraum ist sichtbar, jedoch nur teilweise oder als Umgebung für ein anderes dominantes Motiv.",
        "Einige Innenraum- oder Architekturhinweise sind vorhanden, der Innenraum bleibt jedoch uneindeutig.",
        "Kein erkennbarer Innenraum.",
    ),
    "text_Q07": _task(
        "Finde Bilder, die ein dreidimensionales skulpturales Werk zeigen.",
        "Eine Skulptur oder ein dreidimensionales skulpturales Objekt ist das dominante Motiv.",
        "Eine Skulptur, Büste, Statuette oder ein Relief ist klar sichtbar, aber weniger dominant oder teilweise in einen anderen Kontext eingebettet.",
        "Eine skulpturale Form ist angedeutet, Medium oder Dreidimensionalität bleiben jedoch unsicher.",
        "Keine Skulptur ist sichtbar.",
    ),
    "text_Q08": _task(
        "Finde Bilder mit einem Textilobjekt oder einem Werk, dessen Materialcharakter klar textilbasiert ist.",
        "Ein Textil, Teppich, Kleidungsstück, Stoffpaneel, eine Stickerei oder ein vergleichbares Textilobjekt ist das dominante Motiv.",
        "Textiles Material ist klar vorhanden und visuell wichtig, aber nicht das einzige Motiv.",
        "Eine textilartige Oberfläche oder ein Muster ist angedeutet, das Material bleibt jedoch unsicher.",
        "Kein Textil ist sichtbar.",
    ),
    "text_Q09": _task(
        "Finde Bilder, die eine aktive Schlacht oder einen bewaffneten Konflikt darstellen.",
        "Ein aktiver Kampf zwischen mehreren Beteiligten ist klar dargestellt.",
        "Ein bewaffneter Konflikt, eine gewaltsame Konfrontation oder militärische Auseinandersetzung ist erkennbar, die vollständige Schlachtsituation aber weniger eindeutig.",
        "Soldaten, Waffen oder militärische Figuren sind vorhanden, ohne dass ein aktiver Kampf sichtbar ist.",
        "Keine Schlacht oder bewaffnete Auseinandersetzung ist sichtbar.",
    ),
    "text_Q10": _task(
        "Finde Bilder, die ein Manuskript, ein handschriftliches Blatt, eine illuminierte Seite oder ein Manuskriptbuch zeigen.",
        "Eine handschriftliche oder illuminierte Manuskriptseite, ein Blatt, Fragment oder Manuskriptbuch ist klar das primäre Objekt.",
        "Eine manuskriptartige Seite oder ein Fragment mit deutlicher Handschrift oder Illumination ist sichtbar, die Einordnung aber weniger sicher.",
        "Eine gedruckte Seite, Zeichnung oder ein schrifttragendes Objekt ist sichtbar, stellt aber nicht eindeutig ein Manuskript dar.",
        "Kein manuskriptartiges Objekt ist sichtbar.",
    ),
    "text_Q11": _task(
        "Finde Porträtdarstellungen, deren Subjekt eine Frau ist.",
        "Eine klar erkennbare Frau ist in einem eindeutigen Porträt dargestellt.",
        "Eine Frau erscheint in einem porträtartigen Kontext oder Gruppenporträt, die Porträtfunktion oder individuelle Hervorhebung ist jedoch weniger klar.",
        "Nur eine Anforderung ist klar erfüllt: entweder ein Porträt ohne erkennbare Frau oder eine Frau in einer Nicht-Porträtszene.",
        "Weder ein weibliches Subjekt noch eine Porträtdarstellung ist vorhanden.",
    ),
    "text_Q12": _task(
        "Finde Gefäße, die visuell als Keramik erkennbar sind.",
        "Ein Gefäß ist klar dargestellt und sein keramisches Material visuell eindeutig.",
        "Ein Gefäß ist klar und Keramik sehr plausibel, das Material aber visuell nicht vollständig sicher.",
        "Nur eine Anforderung ist erfüllt: ein Gefäß mit unsicherem Material oder ein keramisches Objekt, das nicht klar als Gefäß erkennbar ist.",
        "Weder keramisches Material noch ein Gefäß ist erkennbar.",
    ),
    "text_Q13": _task(
        "Finde skulpturale Objekte, deren Material visuell als Bronze erkennbar ist.",
        "Eine Skulptur ist klar dargestellt und Bronze beziehungsweise eine Bronzepatina visuell eindeutig.",
        "Eine metallische Skulptur ist klar und Bronze plausibel, anhand des Bildes aber nicht vollständig sicher.",
        "Nur eine Bedingung ist erfüllt: eine Skulptur mit unklarem Material oder ein Bronzeobjekt, das keine Skulptur ist.",
        "Weder eine Skulptur noch bronzeartiges Material ist erkennbar.",
    ),
    "text_Q14": _task(
        "Finde Bilder, deren visueller Gesamteindruck überwiegend blau ist.",
        "Blau dominiert klar die gesamte visuelle Komposition.",
        "Blau ist eine der prägenden Hauptfarben, dominiert aber nicht vollständig.",
        "Blau erscheint nur in begrenzten Bereichen oder als kleiner Akzent.",
        "Kein visuell bedeutsamer Blauanteil.",
    ),
    "text_Q15": _task(
        "Finde Bilder, die eine Frau in sitzender Haltung zeigen.",
        "Eine klar erkennbare Frau sitzt sichtbar.",
        "Eine Frau sitzt wahrscheinlich, die Haltung ist jedoch teilweise verdeckt, sekundär oder leicht uneindeutig.",
        "Nur eine Anforderung ist klar: eine Frau ohne sitzende Haltung oder eine sitzende Figur, deren Geschlecht nicht als weiblich erkennbar ist.",
        "Weder eine Frau noch eine sitzende Figur ist erkennbar.",
    ),
    "text_Q16": _task(
        "Finde dreidimensionale Skulpturen, deren hauptsächlich dargestellte Form ein menschlicher Kopf ist.",
        "Ein skulptierter menschlicher Kopf oder eine Büste mit dem Kopf als dominantem Motiv ist klar sichtbar.",
        "Eine Büste, ein Reliefkopf oder teilweise erhaltener skulptierter Kopf ist sichtbar, der dreidimensionale oder kopfzentrierte Charakter aber weniger ausschließlich.",
        "Eine Skulptur enthält einen Kopf, der nicht das Hauptmotiv bildet, oder ein gemalter beziehungsweise gezeichneter Kopf ähnelt einer Skulptur.",
        "Kein skulptierter menschlicher Kopf ist sichtbar.",
    ),
    "text_Q17": _task(
        "Finde Landschaftsbilder, in denen Berge ein sichtbares prägendes Element bilden.",
        "Eine Landschaft ist klar dargestellt und Berge sind dominant oder strukturell zentral.",
        "Berge sind innerhalb einer Landschaft klar vorhanden, bilden aber nicht das dominante Element.",
        "Eine Landschaft mit Hügeln, Felsen oder uneindeutig erhöhtem Gelände ist sichtbar, Berge bleiben jedoch unsicher.",
        "Keine Berglandschaft ist sichtbar.",
    ),
    "text_Q18": _task(
        "Finde Bilder, deren zentraler visueller Inhalt aus zwei Figuren besteht.",
        "Genau zwei klar unterscheidbare Hauptfiguren sind dargestellt.",
        "Zwei Hauptfiguren sind klar, jedoch sind kleinere zusätzliche Figuren oder uneindeutige Nebenformen vorhanden.",
        "Figuren sind sichtbar, das Bild enthält aber nur eine Hauptfigur, mehr als zwei gleichwertige Figuren oder ein unsicheres Paar.",
        "Kein erkennbares Figurenpaar.",
    ),
    "text_Q19": _task(
        "Finde Bilder mit einem wiederholten oder strukturierten geometrischen Muster.",
        "Ein wiederholtes geometrisches Muster ist visuell dominant.",
        "Ein klares geometrisches Ornament oder eine Musterstruktur ist vorhanden, aber nicht dominant.",
        "Einzelne geometrische Formen kommen vor, bilden jedoch kein klares Muster.",
        "Kein bedeutsames geometrisches Muster.",
    ),
    "text_Q20": _task(
        "Finde Bilder mit einem wiederholten floralen oder pflanzlichen Dekormuster.",
        "Ein wiederholtes florales oder pflanzliches Muster ist visuell dominant.",
        "Ein klares florales Ornament ist vorhanden, Wiederholung oder Dominanz sind jedoch begrenzt.",
        "Blumen oder Pflanzen sind dargestellt, bilden aber kein Muster.",
        "Kein florales oder pflanzliches Muster.",
    ),
    "text_Q21": _task(
        "Finde Bilder, in denen ein Mann sichtbar rote Kleidung trägt.",
        "Ein klar erkennbarer Mann trägt sichtbar rote Kleidung.",
        "Eine männliche Figur und rote Kleidung sind stark angedeutet, Geschlecht, Kleidungsstück oder Farbzuordnung bleiben jedoch teilweise uneindeutig.",
        "Ein Mann ist vorhanden und Rot erscheint an anderer Stelle im Bild, oder rote Kleidung wird von einer nicht als Mann erkennbaren Person getragen.",
        "Kein Mann mit roter Kleidung.",
    ),
    "text_Q22": _task(
        "Finde Gefäße, die sowohl keramisch als auch sichtbar blau sind.",
        "Ein Gefäß ist klar keramisch und Blau ist eine prägende Farbe des Gefäßes.",
        "Alle drei Anforderungen sind stark angedeutet, ein Attribut bleibt jedoch visuell unsicher oder weniger hervorgehoben.",
        "Nur eine oder zwei Anforderungen sind erfüllt.",
        "Keine bedeutsame Übereinstimmung mit Gefäß, keramischem Material und blauer Farbe.",
    ),
    "text_Q23": _task(
        "Finde Bilder, die eine Person auf einem Pferd sitzend und reitend zeigen.",
        "Eine Person sitzt klar auf einem Pferd und steht sichtbar in einer Reitbeziehung zu ihm.",
        "Eine berittene Figur auf einem Pferd ist sehr plausibel, aber teilweise verdeckt oder stilisiert.",
        "Eine Person und ein Pferd sind beide vorhanden, die Person reitet das Pferd jedoch nicht.",
        "Keine Reitbeziehung zwischen Person und Pferd.",
    ),
    "text_Q24": _task(
        "Finde Bilder, die eine Person beim aktiven Spielen eines Musikinstruments zeigen.",
        "Eine Person spielt klar erkennbar ein identifizierbares Musikinstrument.",
        "Eine Person hält ein Instrument in einer plausiblen Spielhaltung, das aktive Spielen ist aber nicht vollständig klar.",
        "Eine Person und ein Instrument sind ohne Spielbeziehung vorhanden, oder das Instrument erscheint allein.",
        "Keine Person spielt ein Musikinstrument.",
    ),
    "text_Q25": _task(
        "Finde Bilder, in denen eine Frau ein Kind hält oder körperlich stützt.",
        "Eine klar erkennbare Frau hält oder stützt sichtbar ein Kind.",
        "Eine Frau und ein Kind stehen in engem körperlichem Kontakt und das Halten ist sehr plausibel, aber teilweise verdeckt.",
        "Eine Frau und ein Kind sind beide vorhanden, ohne klare Haltebeziehung, oder die haltende Person ist nicht klar als Frau erkennbar.",
        "Keine Haltebeziehung zwischen Frau und Kind.",
    ),
    "text_Q26": _task(
        "Finde Szenen mit einer Gruppe von Menschen, die räumlich um einen Tisch angeordnet ist.",
        "Drei oder mehr Personen sind klar um einen erkennbaren Tisch positioniert.",
        "Eine Gruppe und ein Tisch sind vorhanden, die Anordnung um den Tisch ist aber teilweise verdeckt oder unvollständig.",
        "Menschen und ein Tisch sind ohne klare Gruppenanordnung vorhanden, oder es sind nur zwei Personen beteiligt.",
        "Keine Gruppenszene um einen Tisch.",
    ),
    "text_Q27": _task(
        "Finde Bilder mit zwei Hauptfiguren, die einander zugewandt sind.",
        "Genau zwei Hauptfiguren sind einander klar zugewandt.",
        "Zwei Hauptfiguren wirken gegenseitig aufeinander ausgerichtet, Richtung oder Ausschließlichkeit bleiben jedoch teilweise uneindeutig oder kleinere zusätzliche Figuren sind vorhanden.",
        "Zwei Figuren sind vorhanden, aber nicht sichtbar einander zugewandt.",
        "Kein relevantes Figurenpaar.",
    ),
    "text_Q28": _task(
        "Finde Bilder, in denen eine Person vor einer zweiten Figur kniet und auf sie ausgerichtet ist.",
        "Eine Person kniet klar vor einer anderen erkennbaren Figur und ist ihr zugewandt.",
        "Eine kniende Person und eine zweite Figur sind sichtbar, Ausrichtung oder räumliche Vor-Beziehung bleiben jedoch teilweise uneindeutig.",
        "Eine kniende Person erscheint ohne relevante zweite Figur, oder zwei Figuren sind ohne Knierelation vorhanden.",
        "Keine Knierelation vor einer anderen Figur.",
    ),
    "text_Q29": _task(
        "Finde Landschaftsbilder mit einer kleinen menschlichen Figur im Hintergrund.",
        "Eine Landschaft ist klar dargestellt und eine kleine menschliche Figur befindet sich sichtbar im Hintergrund.",
        "Eine Landschaft und eine kleine Figur sind vorhanden, Tiefenwirkung oder Hintergrundposition bleiben jedoch etwas uneindeutig.",
        "Eine Landschaft enthält eine Figur, die nicht klein ist oder nicht im Hintergrund steht, oder eine kleine Figur erscheint ohne bedeutsame Landschaft.",
        "Keine relevante Kombination aus Landschaft, Hintergrund und Figur.",
    ),
    "text_Q30": _task(
        "Finde Bilder, in denen sich eine Person sichtbar innerhalb eines architektonischen Innenraums befindet.",
        "Eine Person befindet sich klar in einem erkennbaren geschlossenen Innenraum.",
        "Eine Person und starke Innenraumhinweise sind sichtbar, der Innenraum ist jedoch nur teilweise oder weniger eindeutig dargestellt.",
        "Nur eine Anforderung ist klar: eine Person ohne erkennbaren Innenraum oder ein Innenraum ohne Person.",
        "Keine Kombination aus Person und Innenraum.",
    ),
    "image_REF-PER-MET-01": _task(
        "Weibliches Einzelporträt als dominantes Bildmotiv",
        "Ein klar erkennbares weibliches Einzelporträt bildet das dominante Bildmotiv.",
        "Ein weibliches Porträt ist klar erkennbar, erscheint jedoch als Ganzfigur, Gruppenporträt oder mit stärkerem szenischem Kontext.",
        "Nur eine Teilbedingung stimmt: eine Frau in einer Nicht-Porträtszene oder ein Porträt ohne erkennbar weibliches Subjekt.",
        "Weder ein weibliches Subjekt noch eine erkennbare Porträtdarstellung.",
    ),
    "image_REF-PER-CLE-01": _task(
        "Hierarchisch geordnete mehrreihige Gruppenporträt-Komposition",
        "Ein Gruppenporträt mit deutlich geordneten Reihen, wiederholten frontalen Figuren und vergleichbarer hierarchischer Gesamtstruktur.",
        "Ein evaluation geordnetes Gruppenporträt mit klarer Reihen- oder Symmetriestruktur, aber abweichendem Format oder weniger strenger Hierarchie.",
        "Mehrere Figuren sind vorhanden, jedoch ohne vergleichbare Porträtfunktion, Reihenstruktur oder Hierarchie; alternativ ein Einzelporträt mit nur oberflächlicher auswertungsbezogener Ähnlichkeit.",
        "Keine relevante Gruppenporträt- oder Ordnungsähnlichkeit.",
    ),
    "image_REF-OBJ-MET-01": _task(
        "Flache runde Schale mit zentralem Tiermotiv und radialem Aufbau",
        "Eine flache runde Schale oder ein vergleichbares rundes Objekt mit zentralem Tiermotiv und radialer Dekoranordnung.",
        "Eine Schale oder Platte mit zentralem figürlichem Motiv beziehungsweise eine vergleichbare kreisförmige Komposition.",
        "Nur der Gefäßtyp, die Kreisform oder ein Tiermotiv stimmt überein.",
        "Weder relevante Objekt- noch Kompositionsähnlichkeit.",
    ),
    "image_REF-OBJ-CLE-01": _task(
        "Kleines einhenkliges Keramikgefäß mit schmalem Hals und figürlichem Tierfries",
        "Ein kleines einhenkliges Keramik- oder Ölgefäß mit schmalem Hals, vergleichbarer bauchiger Form und figürlichem Tierfries.",
        "Ein kleines antikes Keramikgefäß mit ähnlicher Silhouette oder vergleichbarem Tierdekor, wobei Henkel, Hals oder Form abweichen.",
        "Nur der Gefäßtyp, die Keramikoberfläche oder ein Tierfries stimmt überein.",
        "Keine relevante Ähnlichkeit hinsichtlich Objekttyp, Form oder Dekor.",
    ),
    "image_REF-LAN-MET-01": _task(
        "Panoramische horizontale Tuschlandschaft mit rhythmisch verteilten Tiergruppen",
        "Eine stark horizontale beziehungsweise rollenartige monochrome Landschaft mit wiederholten Tiergruppen und vergleichbarem sequenziellem Rhythmus.",
        "Eine panoramische Landschaft oder Herdendarstellung mit klarer horizontaler Wiederholung, wobei Medium oder genaue Tierart abweichen.",
        "Nur Tiere, nur monochrome Zeichnung oder nur ein breites Landschaftsformat stimmen überein.",
        "Keine relevante auswertungsbezogene oder motivische Übereinstimmung.",
    ),
    "image_REF-LAN-CLE-01": _task(
        "Weite Wildnislandschaft mit Gewässer, Bergen und kleinem Gebäude",
        "Eine weite Landschaft mit deutlich erkennbarem Gebirge oder erhöhtem Gelände, Gewässer und kleinem Gebäude beziehungsweise Siedlungselement.",
        "Eine klar erkennbare Berg- oder Gewässerlandschaft, bei der eines der zentralen Elemente fehlt oder deutlich anders gewichtet ist.",
        "Eine allgemeine Landschaft mit nur oberflächlicher Farb-, Licht- oder Naturelementähnlichkeit.",
        "Keine erkennbare Landschaftsähnlichkeit.",
    ),
    "image_REF-ARC-MET-01": _task(
        "Tiefer Kircheninnenraum mit Säulenreihen und linearer Perspektive",
        "Ein tiefer Kirchen- oder Halleninnenraum mit wiederholten Säulen, Bögen und vergleichbarer linearer Perspektive.",
        "Ein klarer architektonischer Innenraum mit starker Tiefenwirkung und vertikalen Stützen, jedoch anderer Gebäudetyp oder abweichender Aufbau.",
        "Nur ein allgemeiner Innenraum oder eine Kirchenaußenansicht ohne vergleichbare räumliche Struktur.",
        "Keine relevante Innenraum- oder Architekturähnlichkeit.",
    ),
    "image_REF-ARC-CLE-01": _task(
        "Horizontal aufgebaute historische Stadtansicht mit dicht gestaffelten Fassaden und wiederholten Dachformen",
        "Eine horizontale historische Stadtansicht mit dicht gestaffelten Gebäuden, wiederholten Giebeln und vergleichbarer linearer Druckgrafik.",
        "Eine Architektur- oder Stadtansicht mit ähnlicher Fassadenverdichtung und horizontalem Aufbau, jedoch abweichendem Medium oder Raumkontext.",
        "Nur einzelne Gebäude, eine Druckgrafik oder ein horizontales Stadtmotiv stimmt überein.",
        "Keine relevante Architektur-, Struktur- oder Layoutähnlichkeit.",
    ),
    "image_REF-SCU-MET-01": _task(
        "Menschliche Porträtbüste als dreidimensionale Skulptur",
        "Eine klar erkennbare menschliche Porträtbüste oder Kopf-Schulter-Skulptur mit vergleichbarer frontaler Präsentation.",
        "Eine menschliche Büste oder ein skulptierter Kopf mit abweichendem Material, Blickwinkel oder stärkerer Stilisierung.",
        "Eine Ganzfigurskulptur oder ein nicht skulpturales Porträt mit ähnlichem Kopf.",
        "Keine relevante skulpturale Porträtähnlichkeit.",
    ),
    "image_REF-SCU-CLE-01": _task(
        "Dynamische menschliche Skulptur mit gespannter diagonaler Aktionspose",
        "Eine dynamische menschliche Skulptur mit deutlich gespannter, ausgestreckter oder diagonaler Aktionspose, idealerweise als Bogenschütze.",
        "Eine dynamische menschliche Skulptur mit vergleichbarer Bewegung oder Silhouette, jedoch ohne Bogen oder mit abweichender Körperhaltung.",
        "Eine statische menschliche Skulptur oder eine nicht skulpturale Darstellung eines Bogenschützen.",
        "Keine relevante Skulptur-, Pose- oder Silhouettenähnlichkeit.",
    ),
    "image_REF-SCE-MET-01": _task(
        "Zentral organisierte mehrfigurige Szene um eine hervorgehobene Hauptgruppe",
        "Eine mehrfigurige religiöse oder zeremonielle Szene mit klarer zentraler Hauptgruppe und auf sie gerichteten Figuren oder Gesten.",
        "Eine vergleichbar zentral organisierte mehrfigurige Szene, jedoch mit abweichender Ikonografie oder weniger deutlicher Hierarchie.",
        "Nur ein religiöses Motiv, eine Mutter-Kind-Darstellung oder eine beliebige Figurengruppe ohne vergleichbare Zentralstruktur.",
        "Keine relevante Szenen- oder Kompositionsähnlichkeit.",
    ),
    "image_REF-SCE-CLE-01": _task(
        "Mehrfigurige zeremonielle Übergabe- oder Stiftungshandlung vor einem monumentalen Figurenbild",
        "Eine klar erkennbare mehrfigurige zeremonielle Übergabe-, Opfer- oder Stiftungshandlung mit gerichteten Gesten und hervorgehobener Zentralfigur.",
        "Eine mehrfigurige historische oder zeremonielle Szene mit vergleichbarer Interaktion, jedoch abweichender Handlung oder Komposition.",
        "Nur eine Figurengruppe, ein klassizistischer Innenraum oder eine kniende Figur stimmt überein.",
        "Keine relevante Handlung, Rollenverteilung oder Szenenähnlichkeit.",
    ),
    "image_REF-MAT-MET-01": _task(
        "Bestickter dekorativer Textilanhänger als eigenständiges Objekt",
        "Ein dekorativer textiler Anhänger oder ein vergleichbares längliches, symmetrisch besticktes Textilobjekt.",
        "Ein besticktes oder dekoratives Textilpanel beziehungsweise ein Anhänger mit ähnlicher Form, aber abweichendem Material oder Dekor.",
        "Nur textile Materialwirkung, längliche Form oder dekorativer Aufbau stimmt überein.",
        "Keine relevante Objekt-, Material- oder Formähnlichkeit.",
    ),
    "image_REF-MAT-CLE-01": _task(
        "Vertikal und symmetrisch gegliedertes bemaltes Textil mit zentraler Gottheit und gerahmten narrativen Bildfeldern",
        "Ein großformatiges bemaltes oder besticktes Textil mit zentraler Figur, symmetrischem Aufbau und umlaufenden narrativen oder dekorativen Registern.",
        "Ein dekoratives Textil oder eine flächige religiöse Darstellung mit vergleichbarer Zentralordnung, jedoch ohne vollständige Registerstruktur.",
        "Nur Textilmaterial, zentrale Figur, Symmetrie oder dekorativer Rahmen stimmt überein.",
        "Keine relevante Material-, Flächen- oder Kompositionsähnlichkeit.",
    ),
    "image_REF-MAN-MET-01": _task(
        "Geöffnete frühneuzeitliche Buchdoppelseite mit dichtem Textsatz und gerahmter Holzschnittillustration",
        "Eine geöffnete historische Buchdoppelseite mit dichtem gedrucktem Text, sichtbarem Buchfalz und einer gerahmten Holzschnitt- oder vergleichbaren Schwarz-Weiß-Illustration in ähnlicher Text-Bild-Anordnung.",
        "Ein geöffnetes historisches Buch oder eine gedruckte Buchseite mit Text und Illustration, bei der Doppelseitenaufbau, Bildposition oder Seitenproportionen abweichen.",
        "Nur ein einzelnes Merkmal stimmt überein, etwa ein geöffnetes Buch, ein gedruckter Textblock, eine historische Buchseite oder ein Holzschnitt.",
        "Keine relevante Übereinstimmung hinsichtlich Buchobjekt, Seitenaufbau oder Text-Bild-Anordnung.",
    ),
    "image_REF-MAN-CLE-01": _task(
        "Handschriftliche Stundenbuchseite mit dichtem gotischem Textblock und farbig verzierten Initialen",
        "Eine mittelalterliche oder vergleichbare handschriftliche Manuskriptseite mit dichtem gotischem beziehungsweise historischem Schriftbild, farbigen Initialen und sichtbarer Buch- oder Codexstruktur.",
        "Eine handschriftliche Manuskript- oder Stundenbuchseite mit Text und Verzierung, bei der Schriftart, Initialen, Seitenaufbau oder Bindung deutlich abweichen.",
        "Nur ein einzelnes Merkmal stimmt überein, etwa eine historische Textseite, ein gebundener Codex, farbige Initialen oder eine allgemein verzierte Buchseite.",
        "Keine relevante Übereinstimmung hinsichtlich Manuskriptseite, historischem Schriftbild oder Buchseitencharakter.",
    ),
}


def localized_task_de(task_id: str) -> LocalizedEvaluationTask:
    try:
        task = EVALUATION_LOCALIZATION_DE[task_id]
    except KeyError as exc:
        raise ValueError(f"Für die auswertungsbezogene Aufgabe {task_id!r} fehlt die deutsche Darstellungsschicht.") from exc
    return {
        "information_need": task["information_need"],
        "relevance_criteria": dict(task["relevance_criteria"]),
    }


def validate_localization_de() -> None:
    expected = {f"text_Q{index:02d}" for index in range(1, 31)}
    expected.update(
        {
            "image_REF-PER-MET-01", "image_REF-PER-CLE-01", "image_REF-OBJ-MET-01", "image_REF-OBJ-CLE-01",
            "image_REF-LAN-MET-01", "image_REF-LAN-CLE-01", "image_REF-ARC-MET-01", "image_REF-ARC-CLE-01",
            "image_REF-SCU-MET-01", "image_REF-SCU-CLE-01", "image_REF-SCE-MET-01", "image_REF-SCE-CLE-01",
            "image_REF-MAT-MET-01", "image_REF-MAT-CLE-01", "image_REF-MAN-MET-01", "image_REF-MAN-CLE-01",
        }
    )
    if set(EVALUATION_LOCALIZATION_DE) != expected:
        missing = sorted(expected - set(EVALUATION_LOCALIZATION_DE))
        unexpected = sorted(set(EVALUATION_LOCALIZATION_DE) - expected)
        raise ValueError(f"Ungültige deutsche Aufgabenlokalisierung; fehlend={missing}, unerwartet={unexpected}")
    for task_id, task in EVALUATION_LOCALIZATION_DE.items():
        if not task["information_need"].strip():
            raise ValueError(f"Deutsches Informationsbedürfnis fehlt für {task_id}.")
        if set(task["relevance_criteria"]) != {"0", "1", "2", "3"}:
            raise ValueError(f"Deutsche Relevanzkriterien sind unvollständig für {task_id}.")
        if any(not value.strip() for value in task["relevance_criteria"].values()):
            raise ValueError(f"Leeres deutsches Relevanzkriterium für {task_id}.")


validate_localization_de()
