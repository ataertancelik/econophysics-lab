# Econophysics Lab — güncel arayüz paketi

Mevcut Django projesinin kök klasörüne paketteki `core/` klasörünü ve `requirements.txt` dosyasını kopyalayın; aynı isimli dosyaları değiştirin.

Bu sürümde `core/views.py`, `core/urls.py`, `core/services/analysis.py`, `core/templates/core/home.html` ve `core/templates/core/correlation.html` güncellenmiştir. `config/settings.py` dosyasını değiştirmeyin.

Jupyter'de proje kökünde çalıştırın:

```python
!python -m pip install -r requirements.txt
!python manage.py check
!python manage.py runserver
```

Ana sayfa: `http://127.0.0.1:8000/`
Korelasyon analizi: `http://127.0.0.1:8000/correlation/`

Akış: önce seçilen korelasyon matrisleri düşük ve yüksek bağımlılık grupları için yan yana gösterilir. Ardından kullanıcı düşük portföy, yüksek portföy ve/veya tekil hisseleri seçip Gauss benzerlik skorlarını hesaplatır. Skor 0–100 arası betimsel bir indekstir; olasılık değildir.
