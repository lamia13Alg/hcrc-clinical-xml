# Guide d'annotation : médicaments et allergies dans 100 notes cliniques synthétiques

**Objectif.** Établir, indépendamment de tout modèle, ce que chaque note dit réellement des médicaments et des allergies du patient. Cette référence humaine sert à vérifier la référence automatique de l'étude.

**Données.** Les notes sont **synthétiques** : elles ont été écrites par un modèle de langage à partir de patients fictifs (Synthea). Elles ne contiennent aucune donnée de patient réel.

## Organisation

- **Deux annotateurs, au moins l'un des deux médecin ou pharmacien.** Ils travaillent **séparément**, sans se consulter et sans voir les sorties des modèles.
- Chaque annotateur remplit sa propre copie de `annotation_sheet.csv` et écrit son identifiant (A1 ou A2) dans la colonne `annotator`.
- Une note peut contenir plusieurs médicaments et allergies : **ajoutez une ligne par élément**, en répétant le numéro de la note.
- Une note sans aucun médicament ni allergie reçoit une seule ligne, avec `section` = `none`.
- **Durée estimée** : 2 à 4 minutes par note, soit environ 4 à 6 heures pour 100 notes.

## Ce qu'il faut annoter

Annotez chaque médicament et chaque allergie **mentionné dans la note**, y compris ceux qui ne sont pas actuels. La colonne `status` dit lequel des cas suivants s'applique :

| status | Quand l'utiliser |
| --- | --- |
| `current` | Le patient le prend actuellement (ou l'allergie est la sienne) |
| `stopped` | Médicament arrêté ou ancien (« discontinued », « stopped », « previously ») |
| `family` | Médicament ou allergie d'un proche (« his father takes… ») |
| `negated` | Explicitement nié (« no allergy to penicillin », « not taking ») |
| `unclear` | La note ne permet pas de trancher |

Pour chaque élément, recopiez **exactement ce que la note écrit** ; une colonne laissée vide signifie « non indiqué dans la note » :

- **name_as_written** : le nom tel qu'il est écrit dans la note.
- **dose** et **unit** : par exemple `10` et `mg`. Si la dose n'est pas écrite, laissez vide ; ne la déduisez pas.
- **frequency** : telle qu'écrite (QD, BID, « twice daily », « as needed »…).
- **route** : telle qu'écrite (oral, PO, IV, topical…). Si la note ne la donne pas, laissez vide, même si elle paraît évidente.
- **reaction** et **severity** : pour les allergies seulement.
- **evidence_text** : le passage exact de la note, une dizaine de mots, qui justifie la ligne.
- **comment** : toute contradiction ou ambiguïté, par exemple une dose différente à deux endroits de la note.

## Règles

1. N'ajoutez rien qui ne soit pas écrit dans la note : pas de connaissance clinique, pas de déduction.
2. Si un même médicament apparaît plusieurs fois avec les mêmes informations, faites une seule ligne. Si les informations diffèrent, faites une ligne par version et expliquez dans `comment`.
3. Ne consultez pas `key_DO_NOT_SHARE_WITH_ANNOTATORS.csv`. Ce fichier sert seulement à relier les notes aux documents après l'annotation.

## Après l'annotation (à faire par l'investigatrice)

1. Calculer l'accord entre les deux annotateurs : kappa de Cohen sur `status`, et F1 sur les couples (nom, attribut).
2. Organiser une séance d'adjudication des désaccords, qui donne une référence humaine consensuelle G~H~.
3. Rendre les deux fichiers d'annotation et la référence consensuelle : les analyses comparant G~H~ aux références automatiques G~S~ et G~N~ et aux deux extracteurs sont préparées pour être lancées dès réception.
