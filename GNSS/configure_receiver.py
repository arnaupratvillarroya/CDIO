import serial
from pyubx2 import SET, UBXMessage, UBXReader

# Puerto en Windows (comprueba en el Administrador de dispositivos si sigue siendo COM3)
port = "COM3"
baudrate = 9600

with serial.Serial(port, baudrate, timeout=2) as ser:
    ubr = UBXReader(ser)

    # 1. Activar UBX-RXM-RAWX (pseudodistancias y fase portadora -> .obs) en USB
    msg_rawx = UBXMessage(
        "CFG",
        "CFG-MSG",
        SET,
        msgClass=0x02,  # RXM
        msgID=0x15,     # RAWX
        rateDDC=0,
        rateUART1=0,
        rateUART2=0,
        rateUSB=1,
        rateSPI=0,
    )
    ser.write(msg_rawx.serialize())

    # 2. Activar UBX-RXM-SFRBX (efemérides -> .nav para RTKLIB/convbin) en USB
    msg_sfrbx = UBXMessage(
        "CFG",
        "CFG-MSG",
        SET,
        msgClass=0x02,  # RXM
        msgID=0x13,     # SFRBX
        rateDDC=0,
        rateUART1=0,
        rateUART2=0,
        rateUSB=1,
        rateSPI=0,
    )
    ser.write(msg_sfrbx.serialize())

    # 3. Configuración de campaña (ZED-F9P): desactivar SBAS/DGNSS y fijar modo solo 3D
    # layers=1 guarda en RAM (se mantiene hasta reiniciar, tal como indica el enunciado)
    cfg_campaign = UBXMessage.config_set(
        layers=1,
        transaction=0,
        cfgData=[
            ("CFG_SIGNAL_SBAS_ENA", 0),     # Desactiva constelación SBAS
            ("CFG_SBAS_USE_DIFFCORR", 0),   # Desactiva correcciones diferenciales DGNSS
            ("CFG_NAVSPG_FIXMODE", 2),      # 2 = Solo posicionamiento 3D (3D only)
        ],
    )
    ser.write(cfg_campaign.serialize())

    # 4. Verificar confirmación (ACK-ACK) del receptor
    print("Enviando configuración y esperando ACK...")
    acks = 0
    for _ in range(30):
        _, parsed = ubr.read()
        if parsed and parsed.identity == "ACK-ACK":
            acks += 1
            print(f"Confirmación recibida ({acks}/3): {parsed}")
            if acks == 3:
                break