from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('about/', views.about, name='about'),
    path('preprocessing/', views.preprocessing, name='preprocessing'),
    path('model_creation/', views.model_creation, name='model_creation'),
    path('prediction/', views.prediction, name='prediction'),
    path('upload_csv/', views.upload_csv, name='upload_csv'),
    path('login/', views.admin_login, name='login'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('logout/', views.admin_logout, name='logout'),
    path('profile/', views.profile, name='profile'),
]