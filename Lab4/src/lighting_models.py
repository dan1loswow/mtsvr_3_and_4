"""Локальные модели отражения Ламберта, Blinn-Phong и Oren-Nayar."""
import numpy as np


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-15)


def shade(normals, light_direction, view_direction, model, material, intensity=1.0, ambient=0.12):
    n = np.asarray(normals, dtype=float)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-15)
    l, v = _unit(light_direction), _unit(view_direction)
    ndotl_raw = n @ l
    ndotv_raw = n @ v
    ndotl = np.clip(ndotl_raw, 0.0, 1.0)
    kd = max(0.0, float(material.get("kd", 0.8)))
    intensity = max(0.0, float(intensity))
    result = ambient + intensity * kd * ndotl
    if model == "blinn_phong":
        h = _unit(l + v)
        ks = max(0.0, float(material.get("ks", 0.25)))
        shininess = max(0.0, float(material.get("shininess", 32)))
        specular = ks * np.maximum(0.0, n @ h) ** shininess
        # A mirror highlight is possible only when the source illuminates the
        # front hemisphere. This also makes a zero light direction harmless.
        result += intensity * np.where(ndotl_raw > 0.0, specular, 0.0)
    elif model == "oren_nayar":
        # Oren-Nayar rough diffuse BRDF. Angles are kept in the visible
        # hemisphere; alpha=max(theta_i,theta_r), beta=min(theta_i,theta_r).
        sigma = np.deg2rad(np.clip(float(material.get("roughness_degrees", 25.0)), 0.0, 90.0))
        s2 = sigma * sigma
        a = 1 - 0.5 * s2 / (s2 + 0.33)
        b = 0.45 * s2 / (s2 + 0.09)
        ndotv = np.clip(ndotv_raw, 0.0, 1.0)
        theta_i, theta_r = np.arccos(ndotl), np.arccos(ndotv)
        alpha = np.maximum(theta_i, theta_r)
        beta = np.minimum(theta_i, theta_r)
        sin_alpha = np.sin(alpha)
        sin_beta = np.sin(beta)
        cos_beta = np.maximum(ndotl, ndotv)
        # At the grazing limit tan(beta) is singular. A bounded denominator
        # keeps the product finite; the incident cosine tends to zero there.
        tan_beta = np.minimum(sin_beta / np.maximum(cos_beta, 1e-8), 1e8)

        # The azimuth is undefined when either direction has no tangent
        # component; defining its cosine as zero makes the correction vanish.
        lp = l - ndotl_raw[..., None] * n
        vp = v - ndotv_raw[..., None] * n
        tangent_product = np.linalg.norm(lp, axis=-1) * np.linalg.norm(vp, axis=-1)
        cos_phi = np.divide(
            np.sum(lp * vp, axis=-1), tangent_product,
            out=np.zeros_like(np.asarray(ndotl, dtype=float)), where=tangent_product > 1e-15,
        )
        cos_phi = np.clip(cos_phi, -1.0, 1.0)
        angular = a + b * np.maximum(0.0, cos_phi) * sin_alpha * tan_beta
        # rho/pi is the diffuse BRDF normalization. Return outgoing diffuse
        # radiance after multiplying by incident irradiance and cos(theta_i).
        oren = intensity * (kd / np.pi) * ndotl * angular
        result = ambient + np.where(ndotv_raw > 0.0, oren, 0.0)
    elif model != "lambert":
        raise ValueError(f"Неизвестная модель отражения: {model}")
    return np.clip(result, 0.0, 1.0)
