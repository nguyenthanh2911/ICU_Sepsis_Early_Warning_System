from __future__ import annotations

from django.urls import path

from . import api_views

urlpatterns = [
    path("health/", api_views.api_health, name="api_health"),
    path("api/alert-count/", api_views.api_alert_count, name="api_alert_count"),
    path("api/patients/", api_views.api_patients_list, name="api_patients_list"),
    path("api/patients/<str:patient_id>/", api_views.api_patient_detail, name="api_patient_detail"),
    path("api/alerts/", api_views.api_alerts_list, name="api_alerts_list"),
    path("api/alerts/<str:alert_id>/acknowledge/", api_views.api_acknowledge_alert, name="api_acknowledge_alert"),
    path("api/system/health/", api_views.api_system_health, name="api_system_health"),
]
