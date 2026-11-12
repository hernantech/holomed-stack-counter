#include "overlay.h"

void Overlay::rebuildDisplay()
{
    m_shapes->setRows({});
    m_dots->setRows({});
    m_heat->setRows({});
    m_tags->setRows({});
    m_glance->setRows({});
    m_pulses->setRows({});
    m_provider->replace({});
}
