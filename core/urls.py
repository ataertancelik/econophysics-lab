
from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('code/', views.code_lab, name='code_lab'),
]
