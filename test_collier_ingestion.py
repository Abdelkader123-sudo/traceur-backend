import atexit
import json
import os
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("MQTT_USER", "collier-test")
os.environ.setdefault("MQTT_PASSWORD", "collier-test")
os.environ.setdefault("MONGO_URI", "mongodb://127.0.0.1:27017")
os.environ.setdefault(
    "JWT_SECRET",
    "collier-ingestion-tests-secret-with-at-least-32-bytes",
)

import main
atexit.register(main.mongo_client.close)


class CollectionMemoire:
    def __init__(self, documents=()):
        self.documents = [deepcopy(document) for document in documents]

    @staticmethod
    def _correspond(document, filtre):
        for cle, valeur in filtre.items():
            courant = document.get(cle)
            if isinstance(valeur, dict):
                if "$ne" in valeur and courant == valeur["$ne"]:
                    return False
            elif courant != valeur:
                return False
        return True

    def find_one(self, filtre, projection=None, sort=None):
        return next(
            (
                deepcopy(document)
                for document in self.documents
                if self._correspond(document, filtre)
            ),
            None,
        )

    def find(self, filtre, projection=None):
        return [
            deepcopy(document)
            for document in self.documents
            if all(document.get(cle) == valeur for cle, valeur in filtre.items())
        ]

    def update_one(self, filtre, modification, upsert=False):
        document = next(
            (
                item
                for item in self.documents
                if self._correspond(item, filtre)
            ),
            None,
        )
        if document is None and upsert:
            document = deepcopy(modification.get("$setOnInsert", {}))
            for cle, valeur in filtre.items():
                if not isinstance(valeur, dict):
                    document.setdefault(cle, valeur)
            self.documents.append(document)
        if document is None:
            return SimpleNamespace(matched_count=0)
        document.update(deepcopy(modification.get("$set", {})))
        return SimpleNamespace(matched_count=1)

    def insert_one(self, document):
        self.documents.append(deepcopy(document))


class DiffuseurMemoire:
    def publier(self, evenement, client_id):
        pass


class IngestionCollierTests(unittest.TestCase):
    def test_device_id_et_horodatage_conservent_l_animal_historique(self):
        maintenant = datetime.now(timezone.utc)
        debut_ancien = maintenant - timedelta(days=3)
        fin_ancien = maintenant - timedelta(days=1)
        documents_colliers = [{
            "client_id": "client-a",
            "collier_id": "imei-123",
            "animal_id": "animal-actuel",
            "revision": 1,
            "affectations": [
                {
                    "animal_id": "animal-vendu",
                    "debut": debut_ancien,
                    "fin": fin_ancien,
                    "affecte_par": "owner-a",
                },
                {
                    "animal_id": "animal-actuel",
                    "debut": fin_ancien,
                    "fin": None,
                    "affecte_par": "owner-a",
                },
            ],
        }]
        positions = CollectionMemoire()
        clients = CollectionMemoire([{
            "_id": "client-a",
            "numero_client": "00000001",
        }])
        animaux = CollectionMemoire([{
            "client_id": "client-a",
            "animal_id": "animal-vendu",
            "ferme": "Ferme principale",
        }])
        timestamp_ancien = debut_ancien + timedelta(hours=1)
        message = SimpleNamespace(
            topic="farm/00000001/data",
            payload=json.dumps({
                "device_id": "imei-123",
                "lat": 36.7,
                "lon": 3.1,
                "vitesse": 0.4,
                "activite": "marche",
                "timestamp": timestamp_ancien.isoformat(),
            }).encode("utf-8"),
        )

        with (
            patch.object(main, "colliers", CollectionMemoire(documents_colliers)),
            patch.object(main, "positions", positions),
            patch.object(main, "clients_col", clients),
            patch.object(main, "animaux", animaux),
            patch.object(main, "diffuseur", DiffuseurMemoire()),
            patch.object(main, "gerer_alerte"),
            patch.object(main, "verifier_troupeau"),
            patch.object(main, "verifier_pature"),
        ):
            main.on_message(None, None, message)

        self.assertEqual(len(positions.documents), 1)
        self.assertEqual(positions.documents[0]["animal_id"], "animal-vendu")
        self.assertEqual(positions.documents[0]["collier_id"], "imei-123")
        self.assertEqual(positions.documents[0]["timestamp"], timestamp_ancien)

    def test_collier_silencieux_hors_zone_declenche_les_deux_alertes(self):
        maintenant = datetime.now(timezone.utc)
        derniere_position = maintenant - timedelta(minutes=5)
        animaux = CollectionMemoire([{
            "client_id": "client-a",
            "animal_id": "animal-1",
            "numero_client": "00000001",
            "ferme": "Ferme principale",
        }])
        positions = CollectionMemoire([{
            "client_id": "client-a",
            "animal_id": "animal-1",
            "lat": 36.82,
            "lon": 10.18,
            "vitesse": 0.0,
            "activite": "repos",
            "timestamp": derniere_position,
        }])
        alertes_stockees = CollectionMemoire()
        zone = {
            "name": "Pâture",
            "coordinates": [
                {"latitude": 36.80, "longitude": 10.17},
                {"latitude": 36.80, "longitude": 10.19},
                {"latitude": 36.81, "longitude": 10.19},
                {"latitude": 36.81, "longitude": 10.17},
            ],
        }
        with (
            patch.object(main, "animaux", animaux),
            patch.object(main, "positions", positions),
            patch.object(main, "_client_id", side_effect=lambda value: value),
            patch.object(main, "P", return_value={"delai_collier_s": 60}),
            patch.object(main, "zone_active", return_value=zone),
            patch.object(main, "alerts", alertes_stockees),
            patch.object(main, "diffuseur", DiffuseurMemoire()),
        ):
            main.verifier_colliers("client-a")

        alertes = {
            alerte["type"]: alerte for alerte in alertes_stockees.documents
        }
        self.assertIn("hors_pature", alertes)
        self.assertIn("collier_silencieux", alertes)
        self.assertEqual(
            alertes["hors_pature"]["timestamp"],
            derniere_position,
        )
        self.assertGreater(
            alertes["collier_silencieux"]["timestamp"],
            derniere_position,
        )

    def test_position_connue_dans_la_zone_ne_resout_pas_une_alerte_perimee(self):
        maintenant = datetime.now(timezone.utc)
        animaux = CollectionMemoire([{
            "client_id": "client-a",
            "animal_id": "animal-1",
            "numero_client": "00000001",
        }])
        positions = CollectionMemoire([{
            "client_id": "client-a",
            "animal_id": "animal-1",
            "lat": 36.805,
            "lon": 10.18,
            "vitesse": 0.0,
            "activite": "repos",
            "timestamp": maintenant - timedelta(minutes=5),
        }])
        zone = {
            "name": "Pâture",
            "coordinates": [
                {"latitude": 36.80, "longitude": 10.17},
                {"latitude": 36.80, "longitude": 10.19},
                {"latitude": 36.81, "longitude": 10.19},
                {"latitude": 36.81, "longitude": 10.17},
            ],
        }
        with (
            patch.object(main, "animaux", animaux),
            patch.object(main, "positions", positions),
            patch.object(main, "_client_id", side_effect=lambda value: value),
            patch.object(main, "P", return_value={"delai_collier_s": 60}),
            patch.object(main, "zone_active", return_value=zone),
            patch.object(main, "gerer_alerte") as gerer_alerte,
        ):
            main.verifier_colliers("client-a")

        self.assertEqual(
            [appel.args[1] for appel in gerer_alerte.call_args_list],
            ["collier_silencieux"],
        )


if __name__ == "__main__":
    unittest.main()
