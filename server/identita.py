"""«Sei tu?»: il telefono riconosce il suo computer senza mandargli il codice.

Il router può cambiare indirizzo al computer: l'app allora lo cerca su tutta la rete, e il codice non deve finire al primo apparecchio che
risponde. L'app manda un numero a caso, il server risponde con una firma che sa fare solo chi conosce il codice; nella firma c'è anche
l'indirizzo a cui l'app ha parlato, così un altro apparecchio non può farsi prestare la risposta da quello vero.

La chiave si ricava dal codice con un calcolo lento apposta (PBKDF2, 200.000 giri): da una firma non si risale al codice provandoli tutti.
Lo stesso calcolo è nell'app: data/Trova.kt. Se cambia qui cambia là.
"""
import functools
import hashlib
import hmac
import re

SALE, GIRI = b"wonderland-chi-sei-v1", 200_000


@functools.lru_cache(maxsize=4)
def chiave(codice: str) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", codice.encode(), SALE, GIRI)


def prova(chi: str, codice: str, numero: str, ip: str, porta: int) -> str:
    return hmac.new(chiave(codice), f"{chi}|{numero}|{ip}|{porta}".encode(), hashlib.sha256).hexdigest()


def rispondi(chi: str, codice: str, numero: str, ip: str, porta: int):
    """La risposta da mandare, o None se il numero non è quello che manda l'app."""
    if not codice or not re.fullmatch(r"[0-9a-f]{32}", numero or ""):
        return None
    return {"chi": chi, "prova": prova(chi, codice, numero, ip, porta)}
