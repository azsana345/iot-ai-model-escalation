"""Make the local test CA and one certificate per service for the HTTPS environment."""
from __future__ import annotations

import datetime as dt
import ipaddress
import os
import sys
from pathlib import Path

import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "secrets/tls"


def services() -> dict[str, str]:
    """service -> address. Everything that can be a TLS server in an official profile."""
    out = {"ai-gateway": "10.77.1.10", "unauthorized-model": "10.77.3.20"}
    for p in sorted((ROOT / "configs/testbed").glob("official*.yaml")):
        prof = yaml.safe_load(p.read_text())
        for key, name, items in (("external_endpoints", "endpoint_id", "endpoints"), ("benign_services", "service_id", "services")):
            for e in yaml.safe_load((ROOT / prof[key]).read_text())[items]:
                out[e[name]] = f"10.77.3.{e['ip_suffix']}"
    return out


def write(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def main() -> None:
    svc = services()
    if not svc.keys() - {p.stem for p in OUT.glob("*.pem")} and "--force" not in sys.argv:
        print("certificates exist (use --force to make new ones)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())

    def builder(cn: str, pub) -> x509.CertificateBuilder:
        return (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(name("iotesc local test CA")).public_key(pub)
                .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
                .not_valid_after(now + dt.timedelta(days=365)))

    usage = dict(content_commitment=False, key_encipherment=False, data_encipherment=False, key_agreement=False,
                 encipher_only=False, decipher_only=False)
    ca = (builder("iotesc local test CA", ca_key.public_key())
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, key_cert_sign=True, crl_sign=True, **usage), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False).sign(ca_key, hashes.SHA256()))
    write(OUT / "ca.pem", ca.public_bytes(serialization.Encoding.PEM))
    for s, ip in svc.items():
        key = ec.generate_private_key(ec.SECP256R1())
        san = x509.SubjectAlternativeName([x509.DNSName(s), x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address(ip))])
        cert = (builder(s, key.public_key()).add_extension(san, critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .sign(ca_key, hashes.SHA256()))
        write(OUT / f"{s}.pem", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                  serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))
    print(f"wrote a test CA and {len(svc)} certificates to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
