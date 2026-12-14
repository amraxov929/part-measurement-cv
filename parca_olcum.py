#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import statistics
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import font as tkfont
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

KLASOR = os.path.dirname(os.path.abspath(__file__))


MIN_DIS_ALAN = 1500       
MIN_DELIK_ALAN = 400      
KENAR_PAYI = 4            

DOLULUK_ESIGI = 0.88      
DAIRE_MAX_SAPMA = 0.018   
DAIRE_MIN_YUVARLAKLIK = 0.70

# Arayuz renkleri ve tasarim oranlari 
SARI, TURUNCU, SIYAH, BEYAZ = "#FFEE00", "#FF8C28", "#000000", "#FFFFFF"
PANEL_X, PANEL_Y = 0.090, 0.112
PANEL_W, PANEL_H = 0.514, 0.814
BTN_X, BTN_Y = 0.720, 0.372
BTN_W, BTN_H = 0.195, 0.134
BTN_MIN_YUK, BTN_MIN_GEN = 56, 150

# Cizim: yazi/cizgi olculeri goruntu YUKSEKLIGININ kesri olarak hesaplanir
ORAN_OLCU, ORAN_KOSE, ORAN_UYARI = 0.044, 0.030, 0.030
DORTGEN_DIS_OLCU_GOSTER = False   

YESIL, KIRMIZI = (0, 255, 0), (0, 0, 255)          
YESIL_RGB, KIRMIZI_RGB, BEYAZ_RGB = (0, 255, 0), (255, 60, 60), (255, 255, 255)

VARSAYILAN_GEN = 800     

# Otsu'nun buldugu esige eklenen fark. Kenar telafisi icin kullanilir:
#   EKSI deger -> parca kucultur, DELIK BUYUR  (ic cap artar, dis cap azalir)
#   ARTI deger -> parca buyutur, delik kucultur
# Kalibrasyon dosyasina kaydedilir; olcum ve kalibrasyon hep ayni esikle calisir.
ESIK_KAYMASI = 0


def esik_kaymasi_ayarla(deger: int) -> None:
    global ESIK_KAYMASI
    ESIK_KAYMASI = int(deger)


class Kalibrasyon:
    DOSYA = "kalibrasyon.json"

    def __init__(self, px_mm: Optional[float] = None, referans_mm: float = 50.0,
                 esik_kaymasi: int = 0):
        self.px_mm = px_mm
        self.referans_mm = referans_mm
        self.esik_kaymasi = esik_kaymasi

    @property
    def hazir(self) -> bool:
        return self.px_mm is not None and self.px_mm > 0

    def mm(self, px: Optional[float]) -> Optional[float]:
        if px is None or not self.hazir:
            return None
        return px / self.px_mm

    def kaydet(self) -> None:
        with open(os.path.join(KLASOR, self.DOSYA), "w", encoding="utf-8") as f:
            json.dump({"px_mm": self.px_mm, "referans_mm": self.referans_mm,
                       "esik_kaymasi": self.esik_kaymasi}, f)

    @classmethod
    def yukle(cls) -> "Kalibrasyon":
        try:
            with open(os.path.join(KLASOR, cls.DOSYA), encoding="utf-8") as f:
                d = json.load(f)
            return cls(d.get("px_mm"), d.get("referans_mm", 50.0),
                       int(d.get("esik_kaymasi", 0)))
        except (OSError, ValueError):
            return cls()


@dataclass
class Delik:
    merkez: Tuple[float, float]
    elips: Tuple
    cap_px: float
    cap_mm: Optional[float] = None


@dataclass
class Olcum:
    sekil: str                       
    kontur: np.ndarray
    dis_elips: Optional[Tuple] = None
    dis_cap_px: Optional[float] = None
    dis_cap_mm: Optional[float] = None
    koseler: Optional[np.ndarray] = None
    dis_en_px: Optional[float] = None
    dis_boy_px: Optional[float] = None
    dis_en_mm: Optional[float] = None
    dis_boy_mm: Optional[float] = None
    delikler: List[Delik] = field(default_factory=list)
    kenara_degiyor: bool = False

    @property
    def gecerli(self) -> bool:
        return not self.kenara_degiyor


def ikili_goruntu(kare: np.ndarray) -> np.ndarray:
    gri = kare if kare.ndim == 2 else cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    bulanik = cv2.GaussianBlur(gri, (5, 5), 0)
    otsu_esik, ikili = cv2.threshold(bulanik, 0, 255,
                                     cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ESIK_KAYMASI:
        # Otsu'nun bulduguna sabit bir fark ekleyip yeniden esikle
        yeni = max(0.0, min(255.0, otsu_esik + ESIK_KAYMASI))
        _, ikili = cv2.threshold(bulanik, yeni, 255, cv2.THRESH_BINARY_INV)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, cekirdek, iterations=1)
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_CLOSE, cekirdek, iterations=1)
    return ikili


def calisma_alani_bul(kare: np.ndarray, pay: int = 8):
    """
    Olcum yapilacak BEYAZ ALANI bulur, (x, y, w, h) dondurur.

    Kameranin gorus alani beyaz zeminden genis olabilir; kenarda kalan
    karanlik bolgeler siyah oldugu icin "nesne" sanilir ve kadraja degdikleri
    icin kirmizi uyari verirler. Beyaz zemini bulup sadece onun icini
    isleyince bu tamamen ortadan kalkar.

    Kirpma OLCEGI DEGISTIRMEZ (yeniden boyutlandirma yok), bu yuzden mevcut
    kalibrasyon gecerli kalir.
    """
    gri = kare if kare.ndim == 2 else cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    _, parlak = cv2.threshold(gri, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    parlak = cv2.morphologyEx(parlak, cv2.MORPH_CLOSE, cekirdek, iterations=2)

    # RETR_EXTERNAL: beyaz alanin icindeki parca sinirlari etkilemez
    kont, _ = cv2.findContours(parlak, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not kont:
        return None
    x, y, w, h = cv2.boundingRect(max(kont, key=cv2.contourArea))

    # Parlak bolge kucucuk bir lekeyse guvenme, tum kareyi kullan
    if w * h < 0.15 * kare.shape[0] * kare.shape[1]:
        return None
    # Gecis kenari iceri girmesin diye biraz icerden al
    x, y, w, h = x + pay, y + pay, w - 2 * pay, h - 2 * pay
    if w < 50 or h < 50:
        return None
    return (x, y, w, h)


def alani_uygula(kare: np.ndarray, alan):
    if alan is None:
        return kare
    x, y, w, h = alan
    return kare[y:y + h, x:x + w]


def _elips_sapmasi(kontur: np.ndarray, elips) -> float:
    (cx, cy), (d1, d2), aci = elips
    a, b = d1 / 2.0, d2 / 2.0
    if a <= 0 or b <= 0:
        return float("inf")
    n = kontur.reshape(-1, 2).astype(np.float64)
    t = np.deg2rad(aci)
    dx, dy = n[:, 0] - cx, n[:, 1] - cy
    xp = dx * np.cos(t) + dy * np.sin(t)
    yp = -dx * np.sin(t) + dy * np.cos(t)
    return float(np.std(np.sqrt((xp / a) ** 2 + (yp / b) ** 2)))


def sekil_belirle(kontur: np.ndarray) -> str:
    alan = cv2.contourArea(kontur)
    if alan <= 0 or len(kontur) < 5:
        return "diger"
    (_, _), (w, h), _ = cv2.minAreaRect(kontur)
    if w <= 0 or h <= 0:
        return "diger"

    if alan / (w * h) >= DOLULUK_ESIGI:            
        cevre = cv2.arcLength(kontur, True)
        kose = cv2.approxPolyDP(kontur, 0.02 * cevre, True)
        if len(kose) == 4 and cv2.isContourConvex(kose):
            return "dortgen"
        return "diger"

    elips = cv2.fitEllipse(kontur)                 
    (_, _), (d1, d2), _ = elips
    buyuk, kucuk = max(d1, d2), min(d1, d2)
    if buyuk <= 0:
        return "diger"
    if (_elips_sapmasi(kontur, elips) <= DAIRE_MAX_SAPMA
            and kucuk / buyuk >= DAIRE_MIN_YUVARLAKLIK):
        return "daire"
    return "diger"


def _elips_olc(kontur: np.ndarray) -> Tuple[Tuple, float]:
    if len(kontur) >= 5:
        elips = cv2.fitEllipse(kontur)
        (_, _), (d1, d2), _ = elips
    else:
        (cx, cy), r = cv2.minEnclosingCircle(kontur)
        d1 = d2 = 2.0 * r
        elips = ((cx, cy), (d1, d2), 0.0)
    return elips, float((d1 + d2) / 2.0)


def analiz(kare: np.ndarray, kal: Optional[Kalibrasyon] = None) -> List[Olcum]:
    ikili = ikili_goruntu(kare)
    yuk, gen = kare.shape[:2]

    konturlar, hiy = cv2.findContours(ikili, cv2.RETR_CCOMP,
                                      cv2.CHAIN_APPROX_NONE)
    if hiy is None or len(konturlar) == 0:
        return []
    hiy = hiy[0]

    parcalar = []
    for i, satir in enumerate(hiy):
        if satir[3] != -1 or cv2.contourArea(konturlar[i]) < MIN_DIS_ALAN:
            continue
        delikler = []
        c = satir[2]
        while c != -1:
            if cv2.contourArea(konturlar[c]) >= MIN_DELIK_ALAN:
                delikler.append(konturlar[c])
            c = hiy[c][0]
        delikler.sort(key=cv2.contourArea, reverse=True)
        parcalar.append((konturlar[i], delikler))
    parcalar.sort(key=lambda p: cv2.contourArea(p[0]), reverse=True)

    sonuclar: List[Olcum] = []
    for dis, delik_konturlari in parcalar:
        sekil = sekil_belirle(dis)
        if sekil == "diger":
            continue

        o = Olcum(sekil=sekil, kontur=dis)
        x, y, w, h = cv2.boundingRect(dis)
        o.kenara_degiyor = (x <= KENAR_PAYI or y <= KENAR_PAYI
                            or x + w >= gen - KENAR_PAYI
                            or y + h >= yuk - KENAR_PAYI)

        if sekil == "dortgen":
            kutu = cv2.minAreaRect(dis)
            (_, _), (kw, kh), _ = kutu
            o.koseler = cv2.boxPoints(kutu)
            o.dis_en_px, o.dis_boy_px = float(min(kw, kh)), float(max(kw, kh))
        else:
            o.dis_elips, o.dis_cap_px = _elips_olc(dis)

        for dk in delik_konturlari:
            elips, cap = _elips_olc(dk)
            o.delikler.append(Delik(merkez=elips[0], elips=elips, cap_px=cap))

        if kal is not None and kal.hazir:
            o.dis_cap_mm = kal.mm(o.dis_cap_px)
            o.dis_en_mm = kal.mm(o.dis_en_px)
            o.dis_boy_mm = kal.mm(o.dis_boy_px)
            for d in o.delikler:
                d.cap_mm = kal.mm(d.cap_px)

        sonuclar.append(o)
    return sonuclar


_FONT_ADAYLARI = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]
_font_onbellek = {}


def font_al(boyut: int):
    if boyut in _font_onbellek:
        return _font_onbellek[boyut]
    for yol in _FONT_ADAYLARI:
        try:
            f = ImageFont.truetype(yol, boyut)
            _font_onbellek[boyut] = f
            return f
        except OSError:
            continue
    f = ImageFont.load_default()
    _font_onbellek[boyut] = f
    return f


def _yazi(ciz, xy, metin, renk, boyut):
    ciz.text((int(xy[0]), int(xy[1])), metin, font=font_al(boyut), fill=renk,
             stroke_width=max(boyut // 10, 1), stroke_fill=(0, 0, 0))


def _mm(deger: Optional[float]) -> str:
    return f"{deger:.2f} mm" if deger is not None else "-- mm"


def _sigdir(ciz, x, metin, boyut, genislik) -> int:
    tw = ciz.textlength(metin, font=font_al(boyut))
    return int(max(min(x, genislik - tw - 4), 2))


def _elips_olcekle(elips, s):
    (cx, cy), (d1, d2), aci = elips
    return ((cx * s, cy * s), (d1 * s, d2 * s), aci)


def _cap_cizgisi(bgr, elips, renk, kalinlik):
    (cx, cy), (d1, d2), aci = elips
    r = max(d1, d2) / 2.0
    theta = np.deg2rad(aci + (90.0 if d1 >= d2 else 0.0))
    dx, dy = np.cos(theta) * r, np.sin(theta) * r
    p1 = (int(cx - dx), int(cy - dy))
    p2 = (int(cx + dx), int(cy + dy))
    cv2.line(bgr, p1, p2, renk, max(kalinlik - 1, 1))
    for p in (p1, p2):
        cv2.circle(bgr, p, max(kalinlik + 1, 3), renk, -1)


def isaretle(kare: np.ndarray, sonuclar: List[Olcum],
             hedef: Optional[Tuple[int, int]] = None) -> Image.Image:
    olcek = 1.0
    if hedef is not None:
        olcek = min(hedef[0] / kare.shape[1], hedef[1] / kare.shape[0])
        if olcek < 0.995:
            kare = cv2.resize(kare,
                              (max(int(kare.shape[1] * olcek), 1),
                               max(int(kare.shape[0] * olcek), 1)),
                              interpolation=cv2.INTER_AREA)
        else:
            olcek = 1.0

    if kare.ndim == 2:        
        kare = cv2.cvtColor(kare, cv2.COLOR_GRAY2BGR)
    else:
        kare = kare.copy()

    yuk = kare.shape[0]
    kalinlik = max(int(yuk * 0.005), 2)
    kose_r = max(int(yuk * 0.020), 5)

    for o in sonuclar:
        renk = YESIL if o.gecerli else KIRMIZI
        if o.sekil == "dortgen" and o.koseler is not None:
            kutu = (o.koseler * olcek).astype(np.int32)
            cv2.polylines(kare, [kutu], True, renk, kalinlik)
            for kose in kutu:
                cv2.circle(kare, tuple(kose), kose_r, renk, -1)
                cv2.circle(kare, tuple(kose), kose_r + 3, (0, 0, 0), 2)
        elif o.dis_elips is not None:
            e = _elips_olcekle(o.dis_elips, olcek)
            cv2.ellipse(kare, e, renk, kalinlik)
            _cap_cizgisi(kare, e, renk, kalinlik)
        for d in o.delikler:
            e = _elips_olcekle(d.elips, olcek)
            cv2.ellipse(kare, e, renk, kalinlik)
            _cap_cizgisi(kare, e, renk, kalinlik)

    pil = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    ciz = ImageDraw.Draw(pil)
    p_olcu = max(int(yuk * ORAN_OLCU), 11)
    p_kose = max(int(yuk * ORAN_KOSE), 9)
    p_uyari = max(int(yuk * ORAN_UYARI), 10)

    for o in sonuclar:
        bx, by, _bw, bh = cv2.boundingRect(o.kontur)
        x, y, h = int(bx * olcek), int(by * olcek), int(bh * olcek)
        renk = YESIL_RGB if o.gecerli else KIRMIZI_RGB

        deger = None
        if o.sekil == "daire":
            deger = f"Dış Ø: {_mm(o.dis_cap_mm)}"
        elif o.sekil == "dortgen" and DORTGEN_DIS_OLCU_GOSTER:
            deger = f"{_mm(o.dis_en_mm)} x {_mm(o.dis_boy_mm)}"

        if deger is not None:
            pay = kose_r + 6 if o.sekil == "dortgen" else 4
            ust = max(y - (p_olcu + pay + 8), 2)
            _yazi(ciz, (_sigdir(ciz, x, deger, p_olcu, pil.width), ust),
                  deger, renk, p_olcu)

        if o.sekil == "dortgen" and o.koseler is not None:
            for i, kose in enumerate(o.koseler, 1):
                _yazi(ciz, (kose[0] * olcek + p_kose, kose[1] * olcek - p_kose),
                      f"K{i}", BEYAZ_RGB, p_kose)

        for i, d in enumerate(o.delikler, 1):
            cx, cy = d.merkez[0] * olcek, d.merkez[1] * olcek
            ad = "İç Ø" if len(o.delikler) == 1 else f"D{i} Ø"
            metin = f"{ad}: {_mm(d.cap_mm)}"
            tw = ciz.textlength(metin, font=font_al(p_olcu))
            _yazi(ciz, (_sigdir(ciz, cx - tw / 2, metin, p_olcu, pil.width),
                        cy - p_olcu / 2), metin, renk, p_olcu)

        if o.kenara_degiyor:
            u = "! kadraj kenarında"
            _yazi(ciz, (_sigdir(ciz, x, u, p_uyari, pil.width),
                        min(y + h + 4, pil.height - p_uyari - 4)),
                  u, KIRMIZI_RGB, p_uyari)
    return pil


class KameraKaynagi:
    ad = "bilinmiyor"
    piksel_yolu = ""

    def oku(self):
        raise NotImplementedError

    def kapat(self):
        pass

    @property
    def cozunurluk(self):
        return (0, 0)


class GalaxyKaynak(KameraKaynagi):

    ad = "Daheng Galaxy endustriyel kamera (gxipy)"

    _BAYER = {"bayergb8": cv2.COLOR_BayerGB2GRAY,
              "bayerbg8": cv2.COLOR_BayerBG2GRAY,
              "bayergr8": cv2.COLOR_BayerGR2GRAY,
              "bayerrg8": cv2.COLOR_BayerRG2GRAY}

    def __init__(self, pozlama_us=None, kazanc_db=0.0, binning=0,
                 hedef_gen=VARSAYILAN_GEN):
        import gxipy as gx
        self._gx = gx
        self._dm = gx.DeviceManager()        
        sayi, _ = self._dm.update_device_list()
        if sayi == 0:
            raise RuntimeError("Daheng kamera bulunamadi")
        self._cam = self._dm.open_device_by_index(1)    

        try:
            self._cam.TriggerMode.set(gx.GxSwitchEntry.OFF)  
        except Exception:
            pass

        self._mono = self._mono8_dene(gx)

        if binning and binning > 1:
            for eksen in ("Horizontal", "Vertical"):
                try:
                    getattr(self._cam, f"Binning{eksen}").set(int(binning))
                except Exception:
                    pass

        self._bayer = None if self._mono else self._bayer_kodu()
        self.piksel_yolu = ("Mono8 (kameradan gri)" if self._mono
                            else "Bayer -> gri (hizli)" if self._bayer
                            else "Bayer -> RGB -> gri (yavas)")

        try:
            self._cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
            if pozlama_us:
                self._cam.ExposureTime.set(float(pozlama_us))
        except Exception:
            pass
        try:
            self._cam.GainAuto.set(gx.GxAutoEntry.OFF)
            self._cam.Gain.set(float(kazanc_db))
        except Exception:
            pass

        self._cam.stream_on()
        self._akis = self._cam.data_stream[0]
        self._hedef_gen = hedef_gen
        self._boyut = (0, 0)
        self._akisi_oturt()

    def _mono8_dene(self, gx) -> bool:
        try:
            self._cam.PixelFormat.set(gx.GxPixelFormatEntry.MONO8)
            return True
        except Exception:
            pass
        try:
            for ad, deger in dict(self._cam.PixelFormat.get_range()).items():
                if str(ad).lower().replace("_", "") == "mono8":
                    self._cam.PixelFormat.set(deger)
                    return True
        except Exception:
            pass
        return False

    def _bayer_kodu(self):
        try:
            ad = str(self._cam.PixelFormat.get()[1]).lower().replace("_", "")
        except Exception:
            return None
        return self._BAYER.get(ad)

    def _akisi_oturt(self, saniye=6.0):
        bitis = time.time() + saniye
        while time.time() < bitis:
            try:
                ham = self._akis.get_image(timeout=500)
                if (ham is not None and ham.get_status()
                        == self._gx.GxFrameStatusList.SUCCESS):
                    return True
            except Exception:
                pass
            time.sleep(0.05)
        return False

    def oku(self):
        try:
            ham = self._akis.get_image(timeout=1000)
        except Exception:
            return False, None
        if ham is None or ham.get_status() != self._gx.GxFrameStatusList.SUCCESS:
            return False, None

        if self._mono:
            kare = ham.get_numpy_array()
        elif self._bayer is not None:
            mozaik = ham.get_numpy_array()
            kare = None if mozaik is None else cv2.cvtColor(mozaik, self._bayer)
        else:
            rgb = ham.convert("RGB")
            dizi = None if rgb is None else rgb.get_numpy_array()
            kare = None if dizi is None else np.ascontiguousarray(dizi[:, :, ::-1])
        if kare is None:
            return False, None

        if self._hedef_gen and kare.shape[1] > self._hedef_gen:
            oran = self._hedef_gen / kare.shape[1]
            kare = cv2.resize(kare, (self._hedef_gen,
                                     max(int(kare.shape[0] * oran), 1)),
                              interpolation=cv2.INTER_AREA)
        self._boyut = (kare.shape[1], kare.shape[0])
        return True, kare

    def kapat(self):
        for f in (lambda: self._cam.stream_off(), lambda: self._cam.close_device()):
            try:
                f()
            except Exception:
                pass

    @property
    def cozunurluk(self):
        return self._boyut


class WebcamKaynak(KameraKaynagi):
    def __init__(self):
        backends = ([(cv2.CAP_DSHOW, "DSHOW"), (cv2.CAP_MSMF, "MSMF")]
                    if sys.platform == "win32" else [(cv2.CAP_V4L2, "V4L2")])
        for indeks in (0, 1, 2):
            for backend, adi in backends:
                cap = cv2.VideoCapture(indeks, backend)
                if cap.isOpened():
                    if sys.platform != "win32":
                        cap.set(cv2.CAP_PROP_FOURCC,
                                cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, _ = cap.read()
                    if ok:
                        self._cap = cap
                        self.ad = f"USB webcam ({adi}) #{indeks}"
                        return
                cap.release()
        raise RuntimeError("webcam bulunamadi")

    def oku(self):
        return self._cap.read()

    def kapat(self):
        self._cap.release()

    @property
    def cozunurluk(self):
        return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))


class TestKaynak(KameraKaynagi):
    ad = "Test kaynagi (kamera yok)"

    def __init__(self):
        self._kareler = [self._halka(), self._dortgen()]
        self._i, self._son = 0, time.time()

    @staticmethod
    def _bos(g=800, y=600):
        return np.full((y, g, 3), 255, np.uint8)

    @classmethod
    def _halka(cls):
        k = cls._bos()
        cv2.circle(k, (400, 300), 190, (0, 0, 0), -1)
        cv2.circle(k, (400, 300), 78, (255, 255, 255), -1)
        return k

    @classmethod
    def _dortgen(cls):
        k = cls._bos()
        cv2.rectangle(k, (220, 190), (580, 410), (0, 0, 0), -1)
        cv2.circle(k, (400, 300), 68, (255, 255, 255), -1)
        return k

    def oku(self):
        if time.time() - self._son > 3.0:
            self._i = (self._i + 1) % len(self._kareler)
            self._son = time.time()
        return True, self._kareler[self._i].copy()

    @property
    def cozunurluk(self):
        k = self._kareler[0]
        return (k.shape[1], k.shape[0])


def kaynak_ac(tercih="oto", pozlama_us=None, kazanc_db=0.0, binning=0):
    def galaxy():
        try:
            return GalaxyKaynak(pozlama_us, kazanc_db, binning)
        except Exception:
            return None

    def webcam():
        try:
            return WebcamKaynak()
        except Exception:
            return None

    if tercih == "test":
        return TestKaynak()
    if tercih == "galaxy":
        return galaxy() or TestKaynak()
    if tercih == "usb":
        return webcam() or TestKaynak()
    return galaxy() or webcam() or TestKaynak()


# ============ DUZLEM DUZELTMESI (lens + perspektif + egiklik) ============
# Objektif dunyayi sensore DOGRUSAL OLMAYAN sekilde yansitir: merkezde
# 1 px = 0.131 mm iken kenarda 0.129 veya 0.133 mm olur. Tek bir px/mm
# katsayisi bunu duzeltemez - ayni parca kadrajin farkli yerinde farkli
# olculur.
#
# Cozum: olcum hep AYNI DUZLEMDE yapildigi icin, bilinen olcude bir satranc
# deseni o duzleme konur; her kosenin piksel konumu ile gercek mm konumu
# eslestirilip aradaki bozulma ogrenilir. Sonra her kare metrik olarak
# duzlestirilir. Bu tek islem lens distorsiyonunu, perspektifi ve kamera
# egikligini birden duzeltir; px/mm de kendiliginden cikar.
#
# Sentetik testte olculen iyilesme (ayni halka kadrajin 5 farkli yerinde):
#     dis cap yayilimi  5.481 mm -> 0.158 mm
#     ic cap yayilimi   2.472 mm -> 0.081 mm

POLINOM_DERECE = 4        # 5 asiri uyum yapip bozuyor, 3 yetersiz kaliyor
SATRANC_IC_KOSE = (12, 9)


def _terimler(x, y, derece=POLINOM_DERECE):
    """Iki degiskenli polinomun tum terimleri (derece 4 -> 15 terim)."""
    t = [np.ones_like(x)]
    for d in range(1, derece + 1):
        for i in range(d + 1):
            t.append((x ** (d - i)) * (y ** i))
    return np.stack(t, axis=-1)


def _olcekle(a):
    """Sayisal kararlilik icin normalize et - u,v degerleri 4. kuvvete
    cikarildiginda olcekleme yapilmazsa en kucuk kareler cozumu bozulur."""
    return float(a.mean()), (float(a.std()) or 1.0)


class Duzeltme:
    """Kareyi metrik olarak duzlestiren harita."""

    DOSYA = "lens.json"

    def __init__(self, veri=None):
        self.veri = veri
        self._mx = self._my = None

    @property
    def hazir(self) -> bool:
        return self.veri is not None

    @property
    def px_mm(self):
        return self.veri["px_mm"] if self.veri else None

    def _haritalari_kur(self):
        """Cikti pikselinden kaynak pikseline harita - bir kez hesaplanir."""
        v = self.veri
        gen, yuk = v["cikti"][0], v["cikti"][1]
        gx, gy = np.meshgrid(np.arange(gen, dtype=np.float64),
                             np.arange(yuk, dtype=np.float64))
        X = v["X0"] + gx / v["px_mm"]
        Y = v["Y0"] + gy / v["px_mm"]
        T = _terimler((X - v["Xm"]) / v["Xs"], (Y - v["Ym"]) / v["Ys"],
                      v["derece"])
        self._mx = ((T @ np.array(v["ku"])) * v["us"] + v["um"]).astype(np.float32)
        self._my = ((T @ np.array(v["kv"])) * v["vs"] + v["vm"]).astype(np.float32)

    def uygula(self, kare):
        if not self.hazir:
            return kare
        if self._mx is None:
            self._haritalari_kur()
        return cv2.remap(kare, self._mx, self._my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    def kaydet(self):
        with open(os.path.join(KLASOR, self.DOSYA), "w", encoding="utf-8") as f:
            json.dump(self.veri, f)

    @classmethod
    def yukle(cls):
        try:
            with open(os.path.join(KLASOR, cls.DOSYA), encoding="utf-8") as f:
                return cls(json.load(f))
        except (OSError, ValueError):
            return cls()


def satranc_uret(yol, ic_kose=SATRANC_IC_KOSE, kare_mm=6.0, dpi=600):
    """Yazdirilabilir satranc deseni uretir. %100 olcekte basilmalidir."""
    pmm = dpi / 25.4
    kp = int(round(kare_mm * pmm))
    nx, ny = ic_kose[0] + 1, ic_kose[1] + 1
    kenar = int(round(10 * pmm))
    g = nx * kp + 2 * kenar
    y = ny * kp + 2 * kenar + int(round(8 * pmm))
    im = np.full((y, g), 255, np.uint8)
    for i in range(ny):
        for j in range(nx):
            if (i + j) % 2 == 0:
                cv2.rectangle(im, (kenar + j * kp, kenar + i * kp),
                              (kenar + (j + 1) * kp - 1,
                               kenar + (i + 1) * kp - 1), 0, -1)
    yazi = (f"kare = {kare_mm:g} mm   ic kose = {ic_kose[0]}x{ic_kose[1]}"
            f"   %100 olcekte yazdirin")
    cv2.putText(im, yazi, (kenar, y - int(round(3 * pmm))),
                cv2.FONT_HERSHEY_SIMPLEX, pmm * 0.9, 0, max(int(pmm * 0.5), 1))
    # cv2.imwrite ASCII disi yollarda (orn. Turkce karakterli klasor adi)
    # sessizce basarisiz olur; imencode + dosyaya yazma her yolda calisir.
    ok, tampon = cv2.imencode(".png", im)
    if not ok:
        raise RuntimeError("desen kodlanamadi")
    with open(yol, "wb") as f:
        f.write(tampon.tobytes())
    return (nx * kare_mm, ny * kare_mm)


def lens_kalibre_et(kare_mm, ic_kose=SATRANC_IC_KOSE, kare_sayisi=10,
                    **kamera_ayarlari) -> int:
    """
    Satranc desenini olcum zeminine duz koyup calistirilir.
    Koseleri bulur, piksel <-> mm donusumunu ogrenir, lens.json'a yazar.
    """
    print("=" * 62)
    print(" LENS / DUZLEM KALIBRASYONU")
    print("=" * 62)
    kaynak = kaynak_ac(**kamera_ayarlari)
    print(f"Kamera : {kaynak.ad}")
    print("\nSatranc desenini olcum zeminine DUZ koy.")
    print("ONEMLI: desen olcum alaninin TAMAMINI kaplamali - kapsam disinda")
    print("kalan bolgede duzeltme guvenilir degildir.")
    try:
        input("\nHazir oldugunda Enter'a bas...")
    except (EOFError, KeyboardInterrupt):
        kaynak.kapat()
        return 1

    for _ in range(8):
        kaynak.oku()

    bayrak = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    olcut = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    birikim, sayac = None, 0
    print(f"{kare_sayisi} kare taraniyor...")
    for _ in range(kare_sayisi * 3):
        if sayac >= kare_sayisi:
            break
        ok, kare = kaynak.oku()
        if not ok or kare is None:
            continue
        gri = kare if kare.ndim == 2 else cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        bulundu, kose = cv2.findChessboardCorners(gri, ic_kose, bayrak)
        if not bulundu:
            continue
        kose = cv2.cornerSubPix(gri, kose, (11, 11), (-1, -1), olcut)
        birikim = kose if birikim is None else birikim + kose
        sayac += 1
    boyut = kaynak.cozunurluk
    kaynak.kapat()

    if sayac == 0:
        print("\nHATA: Satranc deseni bulunamadi.")
        print(f"  - ic kose sayisi {ic_kose[0]}x{ic_kose[1]} dogru mu?")
        print("  - desen tamamen kadrajda ve duz mu?")
        print("  - aydinlatma yeterli mi, yansima var mi?")
        return 1

    # Kareler arasi ortalama: kose tespiti alt-piksel hassas ama gurultulu
    kose = birikim / sayac
    u = kose[:, 0, 0].astype(np.float64)
    v = kose[:, 0, 1].astype(np.float64)
    jj, ii = np.meshgrid(np.arange(ic_kose[0]), np.arange(ic_kose[1]))
    X = (jj.ravel() * kare_mm).astype(np.float64)
    Y = (ii.ravel() * kare_mm).astype(np.float64)

    um, us = _olcekle(u)
    vm, vs = _olcekle(v)
    Xm, Xs = _olcekle(X)
    Ym, Ys = _olcekle(Y)
    un, vn = (u - um) / us, (v - vm) / vs
    Xn, Yn = (X - Xm) / Xs, (Y - Ym) / Ys
    A = _terimler(un, vn)
    B = _terimler(Xn, Yn)
    kX = np.linalg.lstsq(A, Xn, rcond=None)[0]
    kY = np.linalg.lstsq(A, Yn, rcond=None)[0]
    ku = np.linalg.lstsq(B, un, rcond=None)[0]
    kv = np.linalg.lstsq(B, vn, rcond=None)[0]

    Xt = (A @ kX) * Xs + Xm
    Yt = (A @ kY) * Ys + Ym
    hata = float(np.sqrt(((Xt - X) ** 2 + (Yt - Y) ** 2).mean()))

    # Cikti olcegi: kaynaktaki yerel cozunurlugu koru (detay kaybetme)
    kose2 = kose.reshape(ic_kose[1], ic_kose[0], 2)
    aralik = np.linalg.norm(np.diff(kose2, axis=1), axis=2)
    px_mm = float(np.median(aralik) / kare_mm)

    pay = kare_mm
    X0, Y0 = X.min() - pay, Y.min() - pay
    gen = int(round((X.max() - X.min() + 2 * pay) * px_mm))
    yuk = int(round((Y.max() - Y.min() + 2 * pay) * px_mm))

    veri = dict(derece=POLINOM_DERECE, kare_mm=kare_mm,
                ic_kose=list(ic_kose), px_mm=px_mm,
                X0=X0, Y0=Y0, cikti=[gen, yuk],
                kaynak_boyut=list(boyut),
                um=um, us=us, vm=vm, vs=vs, Xm=Xm, Xs=Xs, Ym=Ym, Ys=Ys,
                ku=ku.tolist(), kv=kv.tolist(),
                kX=kX.tolist(), kY=kY.tolist())
    Duzeltme(veri).kaydet()

    print(f"\nKullanilan kare : {sayac}")
    print(f"Uyum hatasi     : {hata:.4f} mm")
    print(f"Olcek           : {px_mm:.4f} px/mm  (1 px = {1/px_mm:.4f} mm)")
    print(f"Duzeltilmis alan: {gen}x{yuk} px  "
          f"({gen/px_mm:.1f} x {yuk/px_mm:.1f} mm)")
    print("lens.json yazildi")
    if hata > 0.15:
        print("\nUYARI: Uyum hatasi yuksek. Desen duz durmuyor veya baski")
        print("olcegi hatali olabilir. Kare boyutunu kumpasla dogrula.")
    print("\npx/mm artik buradan geliyor - ayrica --kalibre gerekmez.")
    return 0


def kalibre_et(gercek_mm=None, elle_alan=None, tum_kare=False,
               **kamera_ayarlari) -> int:
    print("=" * 60)
    print(" KALIBRASYON")
    print("=" * 60)

    kaynak = kaynak_ac(**kamera_ayarlari)
    duz = Duzeltme.yukle()
    print(f"Kamera : {kaynak.ad}")
    if duz.hazir:
        print(f"Lens duzeltmesi : VAR ({duz.px_mm:.4f} px/mm)")
    if kaynak.piksel_yolu:
        print(f"Piksel yolu : {kaynak.piksel_yolu}")
    if isinstance(kaynak, TestKaynak):
        print("\nUYARI: Gercek kamera bulunamadi, sentetik goruntu kullaniliyor.")
        print("Bu kalibrasyonun gercek olcumde anlami olmaz.")

    print("\nOlcusunu KUMPASLA bildigin parcayi kameranin TAM ORTASINA koy.")
    print("Parca kadraj kenarina degmemeli.")
    try:
        input("\nHazir oldugunda Enter'a bas...")
    except (EOFError, KeyboardInterrupt):
        kaynak.kapat()
        return 1

    for _ in range(10):                       
        kaynak.oku()

    # Olcum arayuzdekiyle AYNI alanda yapilmali, yoksa olcek uyusmaz
    alan = elle_alan
    if alan is None and not tum_kare:
        ok, ilk = kaynak.oku()
        if ok and ilk is not None:
            alan = calisma_alani_bul(duz.uygula(ilk))
    if alan:
        print(f"Calisma alani : x={alan[0]} y={alan[1]} "
              f"{alan[2]}x{alan[3]} px")

    print("30 kare olculuyor...")
    sekiller, olculer = [], []
    for _ in range(30):
        ok, kare = kaynak.oku()
        if not ok or kare is None:
            continue
        kare = alani_uygula(duz.uygula(kare), alan)
        s = analiz(kare)
        if not s or s[0].kenara_degiyor:
            continue
        o = s[0]
        if o.sekil == "daire" and o.dis_cap_px:
            sekiller.append("daire")
            olculer.append(o.dis_cap_px)
        elif o.sekil == "dortgen" and o.dis_boy_px:
            sekiller.append("dortgen")
            olculer.append(o.dis_boy_px)
    kaynak.kapat()

    if len(olculer) < 5:
        print(f"\nHATA: Parca guvenilir olculemedi ({len(olculer)}/30 kare).")
        print("  - zemin beyaz, parca siyah gorunuyor mu?")
        print("  - parca kadraj kenarina degiyor mu?")
        print("  - sekil daire veya dortgen mi?")
        return 1

    sekil = max(set(sekiller), key=sekiller.count)
    px = statistics.median(olculer)
    sapma = statistics.pstdev(olculer) if len(olculer) > 1 else 0.0
    ne = "dis cap" if sekil == "daire" else "uzun kenar"

    print(f"\nAlgilanan sekil : {sekil.upper()}")
    print(f"Olculen {ne} : {px:.2f} px  (sapma {sapma:.2f} px, "
          f"{len(olculer)}/30 kare)")
    if sapma > 3.0:
        print("UYARI: Olcum kararsiz. Isik titriyor veya duzenek sabit degil.")

    if gercek_mm is None:
        try:
            gercek_mm = float(input(f"\nGercek {ne} olcusu (mm): ")
                              .replace(",", "."))
        except (ValueError, EOFError, KeyboardInterrupt):
            print("Gecersiz olcu. Iptal.")
            return 1
    if gercek_mm <= 0:
        print("Olcu sifirdan buyuk olmali. Iptal.")
        return 1

    kal = Kalibrasyon(px_mm=px / gercek_mm, referans_mm=gercek_mm,
                      esik_kaymasi=ESIK_KAYMASI)
    kal.kaydet()
    print("\n" + "=" * 60)
    print(f" OLCEK : {kal.px_mm:.4f} px/mm   (1 piksel = {1/kal.px_mm:.4f} mm)")
    print(f" Esik kaymasi : {ESIK_KAYMASI:+d}")
    print(" kalibrasyon.json yazildi")
    print("=" * 60)
    print("\nArtik calistirabilirsin:  python3 parca_olcum.py")
    return 0

def dpi_farkindaligi():
    """Windows'ta ekran olceklemesi acikken pencere bulanik gorunmesin."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


class Uygulama:
    def __init__(self, kok, kamera_ayarlari, tamekran=None,
                 elle_alan=None, tum_kare=False):
        self.kok = kok
        self.kamera_ayarlari = kamera_ayarlari
        self.kal = Kalibrasyon.yukle()
        # Lens kalibrasyonu varsa olcek oradan gelir; tek katsayili
        # kalibrasyona gerek kalmaz ve konuma gore sapma ortadan kalkar.
        self.duz = Duzeltme.yukle()
        if self.duz.hazir:
            self.kal = Kalibrasyon(px_mm=self.duz.px_mm,
                                   esik_kaymasi=self.kal.esik_kaymasi)

        self.calisiyor = False
        self.kaynak = None
        self.thread = None
        self.kilit = threading.Lock()
        self._pil = None
        self._tk = None
        self._hata = None
        self._mesaj_bitis = 0.0      # bu ana kadar goruntu basilmaz
        self._alan = elle_alan       # None ise ilk karede otomatik bulunur
        self._alan_arandi = elle_alan is not None or tum_kare
        self._alan_sabit = self._alan_arandi   # elle verildiyse degistirme

        self._olculer(tamekran)
        self._kur()
        self._guncelle()
        self.kok.protocol("WM_DELETE_WINDOW", self.kapat)

    def _olculer(self, tamekran):
        eg, ey = self.kok.winfo_screenwidth(), self.kok.winfo_screenheight()
        if tamekran is None:                  
            tamekran = eg < 1024 or ey < 700
        self.tamekran = tamekran
        self.pen_gen, self.pen_yuk = ((eg, ey) if tamekran
                                      else (min(1240, eg - 40), min(560, ey - 80)))
        g, y = self.pen_gen, self.pen_yuk
        self.panel_x, self.panel_y = int(g * PANEL_X), int(y * PANEL_Y)
        self.panel_gen, self.panel_yuk = int(g * PANEL_W), int(y * PANEL_H)
        self.btn_x, self.btn_y = int(g * BTN_X), int(y * BTN_Y)
        self.btn_gen = max(int(g * BTN_W), BTN_MIN_GEN)
        self.btn_yuk = max(int(y * BTN_H), BTN_MIN_YUK)
        self.kalinlik = max(int(g * 0.004), 3)

    def _kur(self):
        self.kok.title("Parça Ölçüm Sistemi")
        self.kok.configure(bg=SARI)
        self.kok.geometry(f"{self.pen_gen}x{self.pen_yuk}")
        if self.tamekran:
            self.kok.attributes("-fullscreen", True)
            self.kok.config(cursor="none")
            self.kok.bind("<Escape>", lambda e: (
                self.kok.attributes("-fullscreen", False),
                self.kok.config(cursor="")))

        f_btn = tkfont.Font(family="Segoe UI",
                            size=max(int(self.btn_yuk * 0.30), 11), weight="bold")
        f_ekran = tkfont.Font(family="Segoe UI",
                              size=max(int(self.pen_yuk * 0.028), 10))

        k = self.kalinlik
        cerceve = tk.Frame(self.kok, bg=SIYAH)
        cerceve.place(x=self.panel_x - k, y=self.panel_y - k,
                      width=self.panel_gen + 2 * k, height=self.panel_yuk + 2 * k)
        self.ekran = tk.Label(cerceve, bg=BEYAZ, fg="#888888", font=f_ekran,
                              text="Baslat'a basın")
        self.ekran.place(x=k, y=k, width=self.panel_gen, height=self.panel_yuk)

        self.btn = tk.Button(self.kok, text="Baslat", font=f_btn, bg=TURUNCU,
                             fg=SIYAH, activebackground="#FFA050",
                             activeforeground=SIYAH, bd=k, relief="solid",
                             highlightthickness=0, command=self.baslat_durdur)
        self.btn.place(x=self.btn_x, y=self.btn_y,
                       width=self.btn_gen, height=self.btn_yuk)

    def _mesaj(self, metin):
        self.ekran.config(image="", text=metin)
        self._tk = None
        self.kok.update_idletasks()

    def baslat_durdur(self):
        self.durdur() if self.calisiyor else self.baslat()

    def baslat(self):
        self._mesaj("Kamera açılıyor...")
        try:
            self.kaynak = kaynak_ac(**self.kamera_ayarlari)
        except Exception as e:
            self._mesaj(f"Kamera hatası:\n{e}")
            return
        # Uyari mesaji goruntunun altinda kalmasin: birkac saniye ekranda
        # tutulur, o sure boyunca kare basilmaz.
        self._mesaj_bitis = 0.0
        if isinstance(self.kaynak, TestKaynak):
            self._mesaj("Kamera bulunamadı.\nTest görüntüsü gösteriliyor.")
            self._mesaj_bitis = time.time() + 3.0
        elif not self.kal.hazir:
            self._mesaj("Kalibrasyon yapılmamış — ölçüler mm cinsinden\n"
                        "gösterilemez.\n\n"
                        "python3 parca_olcum.py --kalibre")
            self._mesaj_bitis = time.time() + 4.0

        self.calisiyor = True
        self.btn.config(text="Durdur")
        self.thread = threading.Thread(target=self._dongu, daemon=True)
        self.thread.start()

    def durdur(self):
        self.calisiyor = False
        if self.thread:
            self.thread.join(timeout=2.0)
            self.thread = None
        if self.kaynak:
            self.kaynak.kapat()
            self.kaynak = None
        with self.kilit:
            self._pil = None
        if not self._alan_sabit:
            self._alan, self._alan_arandi = None, False
        self.btn.config(text="Baslat")
        self._mesaj("Baslat'a basın")

    def kapat(self):
        self.durdur()
        self.kok.destroy()

    def _dongu(self):
        # Tek bir bozuk kare tum akisi oldurmesin: ust uste hata olmadikca
        # devam edilir. Kalici sorunda ekrana hata basilir, sessizce donmaz.
        ardisik = 0
        while self.calisiyor:
            try:
                ok, kare = self.kaynak.oku()
                if not ok or kare is None:
                    ardisik += 1
                    if ardisik > 100:              # ~3 saniye kare gelmedi
                        self._hata_bildir("Kameradan görüntü gelmiyor.\n"
                                          "Kabloyu ve kamerayı kontrol edin.")
                        return
                    time.sleep(0.03)
                    continue
                kare = self.duz.uygula(kare)

                # Beyaz calisma alani bir kez bulunur ve sabit kalir; her
                # karede yeniden aransa parca kondukça sinirlar oynardi.
                if self._alan is None and not self._alan_arandi:
                    self._alan_arandi = True
                    self._alan = calisma_alani_bul(kare)
                kare = alani_uygula(kare, self._alan)

                sonuclar = analiz(kare, self.kal)
                pil = isaretle(kare, sonuclar,
                               hedef=(self.panel_gen, self.panel_yuk))
                ardisik = 0
            except Exception as e:
                ardisik += 1
                if ardisik > 10:
                    self._hata_bildir(f"Hata:\n{type(e).__name__}: {e}")
                    return
                time.sleep(0.05)
                continue
            with self.kilit:
                self._pil = pil

    def _hata_bildir(self, metin):
        with self.kilit:
            self._hata = metin

    def _guncelle(self):
        with self.kilit:
            pil, hata = self._pil, self._hata
        if hata:
            self.calisiyor = False
            if self.kaynak:                    # kamerayi birakmadan referansi
                try:                           # dusurmeyelim - yoksa sonraki
                    self.kaynak.kapat()        # Baslat'ta "zaten acik" hatasi
                except Exception:              # alinir
                    pass
            self.kaynak, self.thread = None, None
            with self.kilit:
                self._hata, self._pil = None, None
            self.btn.config(text="Baslat")
            self._mesaj(hata)
        elif pil is not None and time.time() >= self._mesaj_bitis:
            self._tk = ImageTk.PhotoImage(pil)
            self.ekran.config(image=self._tk, text="")
        self.kok.after(33, self._guncelle)

def bilgi_yazdir(kamera_ayarlari):
    print(f"Platform : {sys.platform}")
    try:
        import gxipy as gx
        print("gxipy (Daheng Galaxy) : kurulu")
        dm = gx.DeviceManager()
        sayi, bilgi = dm.update_device_list()
        print(f"  bulunan kamera : {sayi}")
        for i in range(sayi):
            b = bilgi[i]
            print(f"    [{i}] {b.get('vendor_name','?')} "
                  f"{b.get('model_name','?')} SN={b.get('sn','?')}")
    except ImportError:
        print("gxipy : KURULU DEGIL")
        print("  cd ~/Desktop/Galaxy_Linux_Python_*/api && "
              "sudo python3 setup.py install")

    kal = Kalibrasyon.yukle()
    print(f"Kalibrasyon : {f'{kal.px_mm:.4f} px/mm' if kal.hazir else 'YOK'}")
    print(f"Esik kaymasi : {ESIK_KAYMASI:+d}")
    duz = Duzeltme.yukle()
    if duz.hazir:
        print(f"Lens duzeltmesi : VAR — {duz.px_mm:.4f} px/mm, "
              f"cikti {duz.veri['cikti'][0]}x{duz.veri['cikti'][1]} px")
    else:
        print("Lens duzeltmesi : YOK  (--lens-kalibre ile yapilir)")

    print("\nKamera aciliyor...")
    k = kaynak_ac(**kamera_ayarlari)
    print(f"  secilen : {k.ad}")
    if k.piksel_yolu:
        print(f"  piksel yolu : {k.piksel_yolu}")

    t0 = time.perf_counter()
    n = 0
    son_kare = None
    for _ in range(20):
        ok, kare = k.oku()
        if ok and kare is not None:
            analiz(kare, kal)
            son_kare = kare
            n += 1
    sure = (time.perf_counter() - t0) / max(n, 1) * 1000
    print(f"  cozunurluk : {k.cozunurluk[0]}x{k.cozunurluk[1]}")
    if n:
        print(f"  parlaklik ort : {son_kare.mean():.0f}")
        print(f"  kare basina : {sure:.1f} ms  ->  {1000/sure:.1f} FPS")
        if sure > 200:
            print("  YAVAS -> '--bin 2' dene (sonra yeniden kalibre et)")
        alan = calisma_alani_bul(son_kare)
        if alan:
            print(f"  calisma alani (beyaz zemin) : x={alan[0]} y={alan[1]} "
                  f"{alan[2]}x{alan[3]} px")
        else:
            print("  calisma alani : bulunamadi, tum kare kullanilacak")
    k.kapat()


def main():
    ap = argparse.ArgumentParser(
        description="Parca Olcum Sistemi",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kalibre", nargs="?", type=float, const=-1.0,
                    metavar="MM", help="kalibrasyon yap (MM verilmezse sorar)")
    ap.add_argument("--kamera", default="oto",
                    choices=["oto", "galaxy", "usb", "test"])
    ap.add_argument("--bin", type=int, default=0, metavar="N",
                    help="NxN binning - goruntu yavassa 2 yap")
    ap.add_argument("--pozlama", type=float, metavar="US",
                    help="pozlama suresi (mikrosaniye), orn. 10000")
    ap.add_argument("--kazanc", type=float, default=0.0, metavar="DB",
                    help="kazanc (dB). Olcumde dusuk tut")
    ap.add_argument("--pencere", action="store_true", help="tam ekrani kapat")
    ap.add_argument("--alan", metavar="X,Y,GEN,YUK",
                    help="olcum alanini elle ver (otomatik bulmayi kapatir)")
    ap.add_argument("--lens-kalibre", type=float, metavar="KARE_MM",
                    help="satranc deseniyle lens/duzlem kalibrasyonu. "
                         "KARE_MM = desendeki bir karenin mm olcusu")
    ap.add_argument("--satranc", metavar="DOSYA.png",
                    help="yazdirilabilir satranc deseni uret")
    ap.add_argument("--kare-mm", type=float, default=6.0, metavar="MM",
                    help="--satranc icin kare olcusu (varsayilan 6)")
    ap.add_argument("--ic-kose", metavar="NxM", default="12x9",
                    help="satranc ic kose sayisi (varsayilan 12x9)")
    ap.add_argument("--esik", type=int, metavar="N",
                    help="Otsu esigine eklenen fark. EKSI deger ic capi "
                         "buyutur / dis capi kucultur. Orn: --esik -8. "
                         "Degistirince YENIDEN KALIBRE ET.")
    ap.add_argument("--tum-kare", action="store_true",
                    help="beyaz alan kirpmasini kapat, tum kareyi kullan")
    ap.add_argument("--bilgi", action="store_true",
                    help="kamerayi tanila ve cik")
    a = ap.parse_args()

    ayarlar = dict(tercih=a.kamera, pozlama_us=a.pozlama,
                   kazanc_db=a.kazanc, binning=a.bin)

    elle_alan = None
    if a.alan:
        try:
            elle_alan = tuple(int(v) for v in a.alan.split(","))
            if len(elle_alan) != 4:
                raise ValueError
        except ValueError:
            ap.error("alan bicimi hatali, ornek: --alan 120,10,520,400")

    # Esik kaymasi: komut satiri > kalibrasyon dosyasi. Dosyaya kaydedildigi
    # icin olcum, kalibrasyonun yapildigi esikle otomatik ayni calisir.
    esik_kaymasi_ayarla(a.esik if a.esik is not None
                        else Kalibrasyon.yukle().esik_kaymasi)

    try:
        ic_kose = tuple(int(t) for t in a.ic_kose.lower().split("x"))
        if len(ic_kose) != 2:
            raise ValueError
    except ValueError:
        ap.error("ic kose bicimi hatali, ornek: --ic-kose 12x9")

    if a.satranc:
        g, y = satranc_uret(a.satranc, ic_kose, a.kare_mm)
        print(f"{a.satranc} yazildi — desen {g:g} x {y:g} mm")
        print("%100 olcekte yazdirin, sonra bir kareyi kumpasla dogrulayin.")
        return 0

    if a.lens_kalibre is not None:
        return lens_kalibre_et(a.lens_kalibre, ic_kose, **ayarlar)

    if a.bilgi:
        bilgi_yazdir(ayarlar)
        return 0
    if a.kalibre is not None:
        return kalibre_et(None if a.kalibre < 0 else a.kalibre,
                          elle_alan, a.tum_kare, **ayarlar)

    dpi_farkindaligi()
    kok = tk.Tk()
    Uygulama(kok, ayarlar, tamekran=False if a.pencere else None,
             elle_alan=elle_alan, tum_kare=a.tum_kare)
    kok.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
