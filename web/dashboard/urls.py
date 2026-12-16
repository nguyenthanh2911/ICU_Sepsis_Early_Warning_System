from __future__ import annotations

from django.urls import path

from . import api_views, views

urlpatterns = [
    path("", views.patient_list, name="patient_list"),
    path("patients/<str:patient_id>/", views.patient_detail, name="patient_detail"),
    path("alerts/", views.alerts_page, name="alerts_page"),
    path("alerts/<str:alert_id>/acknowledge/", views.acknowledge_alert, name="acknowledge_alert"),
    path("api/patient/<str:patient_id>/latest/", views.patient_latest_api, name="patient_latest_api"),
    path("api/alert-count/", views.alert_count_api, name="alert_count_api"),
    # REST API cho Frontend SPA
    path("api/patients/", api_views.api_patients_list, name="api_patients_list"),
    path("api/patients/<str:patient_id>/", api_views.api_patient_detail, name="api_patient_detail"),
    path("api/alerts/", api_views.api_alerts_list, name="api_alerts_list"),
    path("api/alerts/<str:alert_id>/acknowledge/", api_views.api_acknowledge_alert, name="api_acknowledge_alert"),
    path("api/system/health/", api_views.api_system_health, name="api_system_health"),
]
