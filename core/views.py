
from django.shortcuts import render

def home(request):
    return render(request, 'core/home.html')

def code_lab(request):
    return render(request, 'core/code.html')
