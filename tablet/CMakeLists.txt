# HoloTablet: the stack counter's live view for iPad and Android tablets (and a macOS desktop build for development).
# Qt 6.11 kits: ~/Qt/6.11.0/{macos,ios,android_arm64_v8a}. Build scripts: tablet/build_mac.sh, build_ios.sh, build_android.sh.
cmake_minimum_required(VERSION 3.21)
project(HoloTablet VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(APPLE)
    enable_language(OBJCXX)
endif()

find_package(Qt6 6.8 REQUIRED COMPONENTS Core Gui GuiPrivate Quick QuickControls2 Network ShaderTools)
qt_standard_project_setup(REQUIRES 6.8)

set(HOLO_BUNDLE_ID "ai.galoislabs.holomed.tablet" CACHE STRING "iOS bundle id / Android package name")
set(HOLO_TEAM_ID "" CACHE STRING "Apple development team id (Xcode > Settings > Accounts)")

qt_add_executable(HoloTablet
    app/display.h app/display.cpp app/overlay_display.cpp app/overlay_ink.cpp
    app/displaycore.h app/displaycore.cpp
    app/main.cpp
    app/backend.cpp app/backend.h
    app/rowsmodel.cpp app/rowsmodel.h
    app/linkclient.cpp app/linkclient.h
    app/annexb.cpp app/annexb.h
    app/frames.cpp app/frames.h
    app/videodecoder.h
    app/videoitem.cpp app/videoitem.h
    app/nv12node.cpp app/nv12node.h
    app/overlay.cpp app/overlay.h
    app/estimates.cpp app/estimates.h
    app/viewmodel.cpp app/viewmodel.h
    app/snapshot.cpp app/snapshot.h
    app/peninput.cpp app/peninput.h
    app/circlecapture.cpp app/circlecapture.h
    app/islandtotal.cpp app/islandtotal.h
    app/ptz.cpp app/ptz.h
    app/notes.cpp app/notes.h
    app/analytics.cpp app/analytics.h
    app/statsstore.cpp app/statsstore.h
    app/observe.cpp app/observe.h
    app/statsview.cpp app/statsview.h
    app/ink.cpp app/ink.h
    app/platform.h
)

set_source_files_properties(app/qml/Theme.qml PROPERTIES QT_QML_SINGLETON_TYPE TRUE)   # before qt_add_qml_module
qt_add_qml_module(HoloTablet
    URI HoloTablet
    VERSION 1.0
    QML_FILES
        app/qml/Main.qml
        app/qml/MainView.qml
        app/qml/Theme.qml
        app/qml/Btn.qml
        app/qml/Seg.qml
        app/qml/Chip.qml
        app/qml/Toggle.qml
        app/qml/TabBtn.qml
        app/qml/KV.qml
        app/qml/Divider.qml
        app/qml/Heading.qml
        app/qml/LayerRow.qml
        app/qml/Field.qml
        app/qml/Select.qml
        app/qml/Overlay.qml
        app/qml/Circle.qml
        app/qml/NumPad.qml
        app/qml/PadKey.qml
        app/qml/VideoConfirm.qml
        app/qml/StatsPage.qml
        app/qml/StatsChart.qml
)

qt_add_shaders(HoloTablet "holotablet_shaders"
    PREFIX "/shaders"
    BASE app/shaders
    FILES app/shaders/nv12.vert app/shaders/nv12.frag
)

target_include_directories(HoloTablet PRIVATE app)     # the QML type registration includes videoitem.h by name
target_link_libraries(HoloTablet PRIVATE Qt6::Quick Qt6::QuickControls2 Qt6::Network Qt6::GuiPrivate)

if(APPLE)
    target_sources(HoloTablet PRIVATE app/vtdecoder.mm app/metaltex.mm)
    target_link_libraries(HoloTablet PRIVATE
        "-framework VideoToolbox" "-framework CoreMedia" "-framework CoreVideo" "-framework Metal" "-framework Foundation")
endif()

if(IOS)
    target_sources(HoloTablet PRIVATE app/platform_ios.mm platform/ios/Assets.xcassets)     # AppIcon: the HoloMedX mark
    set_source_files_properties(platform/ios/Assets.xcassets PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
    target_link_libraries(HoloTablet PRIVATE "-framework UIKit" "-framework AVFoundation" "-framework UserNotifications")
    set_source_files_properties(app/platform_ios.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    set_target_properties(HoloTablet PROPERTIES
        MACOSX_BUNDLE TRUE
        MACOSX_BUNDLE_GUI_IDENTIFIER "${HOLO_BUNDLE_ID}"
        MACOSX_BUNDLE_BUNDLE_NAME "HoloTablet"
        MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/platform/ios/Info.plist.in"
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${HOLO_BUNDLE_ID}"
        XCODE_ATTRIBUTE_DEVELOPMENT_TEAM "${HOLO_TEAM_ID}"
        XCODE_ATTRIBUTE_CODE_SIGN_STYLE "Automatic"
        XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "2"
        XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET "17.0"
        XCODE_ATTRIBUTE_ASSETCATALOG_COMPILER_APPICON_NAME "AppIcon"
    )
elseif(ANDROID)
    target_sources(HoloTablet PRIVATE app/platform_android.cpp app/mcdecoder.cpp)
    target_link_libraries(HoloTablet PRIVATE mediandk android log)
    set_target_properties(HoloTablet PROPERTIES
        QT_ANDROID_PACKAGE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/platform/android"
        QT_ANDROID_PACKAGE_NAME "${HOLO_BUNDLE_ID}"
        QT_ANDROID_MIN_SDK_VERSION 28
        QT_ANDROID_TARGET_SDK_VERSION 35
        QT_ANDROID_VERSION_NAME "${PROJECT_VERSION}"
        QT_ANDROID_VERSION_CODE 1
    )
    # TLS on Android needs OpenSSL next to Qt (KDAB android_openssl, fetched by build_android.sh)
    if(DEFINED ANDROID_OPENSSL_DIR AND EXISTS "${ANDROID_OPENSSL_DIR}/android_openssl.cmake")
        include("${ANDROID_OPENSSL_DIR}/android_openssl.cmake")
        add_android_openssl_libraries(HoloTablet)
    else()
        message(WARNING "ANDROID_OPENSSL_DIR not set: the app will build but cannot open TLS links")
    endif()
else()
    target_sources(HoloTablet PRIVATE app/platform_desktop.cpp)
    set_target_properties(HoloTablet PROPERTIES MACOSX_BUNDLE TRUE MACOSX_BUNDLE_GUI_IDENTIFIER "${HOLO_BUNDLE_ID}")
endif()

