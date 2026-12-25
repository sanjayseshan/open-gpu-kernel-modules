/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/*!
 * Provides GA102+ specific KernelGsp HAL implementations related to
 * execution of Falcon cores.
 */

#include "gpu/gsp/kernel_gsp.h"

#include "gpu/gpu.h"
#include "gpu/falcon/kernel_falcon.h"
#include "rmgspseq.h"

#include "published/ampere/ga102/dev_falcon_v4.h"
#include "published/ampere/ga102/dev_falcon_second_pri.h"
#include "published/ampere/ga102/dev_fbif_v4.h"
#include "published/ampere/ga102/dev_gc6_island.h"
#include "published/ampere/ga102/dev_gc6_island_addendum.h"
#include "gpu/sec2/kernel_sec2.h"

extern void LogStr(const char *);
extern void LogHex(unsigned long long);
extern void nvx_openrm_get_time_diag(NvU64 *freqOut, NvU32 *fallbackOut);
#ifndef NVX_FLCN_POLL_LIMIT
/* Diagnostic: bound falcon DMA polling by iteration count, not by the shared
 * thread-state deadline, so a wrong clock cannot end FWSEC early. */
#define NVX_FLCN_POLL_LIMIT 4000000U
#endif


static GpuWaitConditionFunc s_dmaPollCondFunc;

typedef struct {
    KernelFalcon *pKernelFlcn;
    NvU32 pollMask;
    NvU32 pollValue;
} DmaPollCondData;

static NvBool
s_dmaPollCondFunc
(
    OBJGPU *pGpu,
    void *pVoid
)
{
    DmaPollCondData *pData = (DmaPollCondData *)pVoid;
    return ((kflcnRegRead_HAL(pGpu, pData->pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD) & pData->pollMask) == pData->pollValue);
}

/*!
 * Poll on either _FULL or _IDLE field of NV_PFALCON_FALCON_DMATRFCMD
 *
 * @param[in]     pGpu            GPU object pointer
 * @param[in]     pKernelFlcn     pKernelFlcn object pointer
 * @param[in]     mode            FLCN_DMA_POLL_QUEUE_NOT_FULL for poll on _FULL; return when _FULL is false
 *                                FLCN_DMA_POLL_ENGINE_IDLE    for poll on _IDLE; return when _IDLE is true
 */
static NV_STATUS
s_dmaPoll_GA102
(
    OBJGPU *pGpu,
    KernelFalcon *pKernelFlcn,
    FlcnDmaPollMode mode
)
{
    NV_STATUS status;
    DmaPollCondData data;

    data.pKernelFlcn = pKernelFlcn;
    if (mode == FLCN_DMA_POLL_QUEUE_NOT_FULL)
    {
        data.pollMask = DRF_SHIFTMASK(NV_PFALCON_FALCON_DMATRFCMD_FULL);
        data.pollValue = DRF_DEF(_PFALCON, _FALCON_DMATRFCMD, _FULL, _FALSE);
    }
    else
    {
        data.pollMask = DRF_SHIFTMASK(NV_PFALCON_FALCON_DMATRFCMD_IDLE);
        data.pollValue = DRF_DEF(_PFALCON, _FALCON_DMATRFCMD, _IDLE, _TRUE);
    }

#if defined(NVX_OPENRM_OS_XP)
    {
        /*
         * Diagnostic: bound falcon DMA polling by iteration count, not by the
         * shared thread-state deadline, so a wrong clock cannot end FWSEC early.
         */
        RMTIMEOUT nvxTimeout;
        NvU32 nvxPolls = 0;
        NvBool nvxSharedLogged = NV_FALSE;

        status = NV_OK;
        gpuSetTimeout(pGpu, GPU_TIMEOUT_DEFAULT, &nvxTimeout, 0);
        while (!s_dmaPollCondFunc(pGpu, &data))
        {
            if (!nvxSharedLogged && gpuCheckTimeout(pGpu, &nvxTimeout) == NV_ERR_TIMEOUT)
            {
                nvxSharedLogged = NV_TRUE;
                LogStr("NVX [OPENRM-FLCN-DMA]: shared deadline expired polls=");
                LogHex(nvxPolls);
                LogStr("\n");
            }
            if (++nvxPolls > NVX_FLCN_POLL_LIMIT)
            {
                LogStr("NVX [OPENRM-FLCN-DMA]: poll limit reached polls=");
                LogHex(nvxPolls);
                LogStr("\n");
                status = NV_ERR_TIMEOUT;
                break;
            }
            osSpinLoop();
        }
    }
#else
    status = gpuTimeoutCondWait(pGpu, s_dmaPollCondFunc, &data, NULL);
#endif
    if (status != NV_OK)
    {
        NV_PRINTF(LEVEL_ERROR, "Error while waiting for Falcon DMA; mode: %d, status: 0x%08x\n", mode, status);
        LogStr("NVX [OPENRM-FLCN-DMA]: poll timeout mode=");
        LogHex(mode);
        LogStr(" status=");
        LogHex(status);
        LogStr(" dmaCmd=");
        LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD));
        LogStr(" trfBase=");
        LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE));
        LogStr(" trfBase1=");
        LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE1));
        LogStr(" trfMoffs=");
        LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFMOFFS));
        LogStr(" trfFboffs=");
        LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFFBOFFS));
        LogStr("\n");
        DBG_BREAKPOINT();
        return status;
    }

    return NV_OK;
}

static NV_STATUS
s_dmaTransfer_GA102
(
    OBJGPU *pGpu,
    KernelFalcon *pKernelFlcn,
    NvU32 dest,
    NvU32 memOff,
    RmPhysAddr srcPhysAddr,
    NvU32 sizeInBytes,
    NvU32 dmaCmd
)
{
    NV_STATUS status = NV_OK;
    NvU32 data;
    NvU32 bytesXfered = 0;

    // Ensure request queue initially has space or writing base registers will corrupt DMA transfer.
    NV_CHECK_OK_OR_RETURN(LEVEL_SILENT, s_dmaPoll_GA102(pGpu, pKernelFlcn, FLCN_DMA_POLL_QUEUE_NOT_FULL));

    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE, NvU64_LO32(srcPhysAddr >> 8));
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFBASE1, NvU64_HI32(srcPhysAddr >> 8) & 0x1FF);

    while (bytesXfered < sizeInBytes)
    {
        // Poll for non-full request queue as writing control registers when full will corrupt DMA transfer.
        NV_CHECK_OK_OR_RETURN(LEVEL_SILENT, s_dmaPoll_GA102(pGpu, pKernelFlcn, FLCN_DMA_POLL_QUEUE_NOT_FULL));

        data = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFMOFFS, _OFFS, dest, 0);
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFMOFFS, data);

        data = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFFBOFFS, _OFFS, memOff, 0);
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFFBOFFS, data);

        // Write the command
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_DMATRFCMD, dmaCmd);

        bytesXfered += FLCN_BLK_ALIGNMENT;
        dest        += FLCN_BLK_ALIGNMENT;
        memOff      += FLCN_BLK_ALIGNMENT;
    }

    //
    // Poll for completion. GA10x+ does not have TCM tagging so DMA operations to/from TCM should
    // wait for DMA to complete before launching another operation to avoid memory ordering problems.
    //
    NV_CHECK_OK_OR_RETURN(LEVEL_SILENT, s_dmaPoll_GA102(pGpu, pKernelFlcn, FLCN_DMA_POLL_ENGINE_IDLE));

    return status;
}

static void
_kgspSetupPkcParams(OBJGPU *pGpu, KernelFalcon *pKernelFlcn, NvU32 hsSigDmemAddr, NvU32 engineIdMask, NvU32 ucodeId)
{
    kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_PARAADDR(0), hsSigDmemAddr);

    kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_ENGIDMASK, engineIdMask);

    kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_BROM_CURR_UCODE_ID,
                           DRF_NUM(_PFALCON2_FALCON, _BROM_CURR_UCODE_ID, _VAL, ucodeId));

    kflcnRiscvRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON2_FALCON_MOD_SEL,
                           DRF_NUM(_PFALCON2_FALCON, _MOD_SEL, _ALGO, NV_PFALCON2_FALCON_MOD_SEL_ALGO_RSA3K));
}

/*!
 * Execute the HS falcon ucode provided in pFlcnUcode on the falcon engine
 * represented by pKernelFlcn and wait for its completion.
 *
 * For _GA102, pFlcnUcode must be of the BOOT_FROM_HS variant.
 *
 * Note: callers are expected to reset pKernelFlcn before calling this
 * function.

 * @param[in]     pGpu            GPU object pointer
 * @param[in]     pKernelGsp      KernelGsp object pointer
 * @param[in]     pFlcnUcode      Falcon ucode to execute
 * @param[in]     pKernelFlcn     KernelFalcon engine to execute on
 * @param[inout]  pMailbox0       Pointer to value of MAILBOX0 to provide/read (or NULL)
 * @param[inout]  pMailbox0       Pointer to value of MAILBOX1 to provide/read (or NULL)
 */
NV_STATUS
kgspExecuteHsFalcon_GA102
(
    OBJGPU *pGpu,
    KernelGsp *pKernelGsp,
    KernelGspFlcnUcode *pFlcnUcode,
    KernelFalcon *pKernelFlcn,
    NvU32 *pMailbox0,
    NvU32 *pMailbox1
)
{
    NV_STATUS status;
    KernelGspFlcnUcodeBootFromHs *pUcode;

    NvU32 data = 0;
    NvU32 dmaCmd;

    NV_ASSERT_OR_RETURN(pFlcnUcode != NULL, NV_ERR_INVALID_ARGUMENT);
    NV_ASSERT_OR_RETURN(pKernelFlcn != NULL, NV_ERR_INVALID_STATE);

    NV_ASSERT_OR_RETURN(pKernelFlcn->bBootFromHs, NV_ERR_NOT_SUPPORTED);
    NV_ASSERT_OR_RETURN(pFlcnUcode->bootType == KGSP_FLCN_UCODE_BOOT_FROM_HS, NV_ERR_NOT_SUPPORTED);

    pUcode = &pFlcnUcode->ucodeBootFromHs;

    NV_ASSERT_OR_RETURN(pUcode->pUcodeMemDesc != NULL, NV_ERR_INVALID_ARGUMENT);

    NV_ASSERT_OR_RETURN(memdescGetAddressSpace(pUcode->pUcodeMemDesc) == ADDR_SYSMEM,
                        NV_ERR_INVALID_ARGUMENT);

    kflcnDisableCtxReq_HAL(pGpu, pKernelFlcn);

    // Program TRANSCFG to fetch the DMA data
    data = GPU_REG_RD32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */));
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _TARGET, _COHERENT_SYSMEM, data);
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _MEM_TYPE, _PHYSICAL, data);
    GPU_REG_WR32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */), data);

    // Prepare DMA command
    dmaCmd = 0;
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _WRITE, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SIZE, _256B, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _CTXDMA, 0, dmaCmd);

    // Prepare DMA command for IMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _TRUE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x1, dmaCmd);

    // Perform DMA for IMEM
    {
        RmPhysAddr srcPhysAddr = memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0);
        srcPhysAddr = srcPhysAddr + pUcode->codeOffset - pUcode->imemVa;

        status = s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                                     pUcode->imemPa,    // dest
                                     pUcode->imemVa,    // memOff
                                     srcPhysAddr,       // srcPhysAddr
                                     pUcode->imemSize,  // sizeInBytes
                                     dmaCmd);
        if (status != NV_OK)
        {
            LogStr("NVX [OPENRM-HSFLCN]: IMEM dma failed status=");
            LogHex(status);
            LogStr(" basePA=");
            LogHex(memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0));
            LogStr(" codeOff=");
            LogHex(pUcode->codeOffset);
            LogStr(" imemVa=");
            LogHex(pUcode->imemVa);
            LogStr(" imemSize=");
            LogHex(pUcode->imemSize);
            LogStr("\n");
            return status;
        }
    }

    // Prepare DMA command for DMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x0, dmaCmd);
    if (pUcode->dmemVa != FLCN_DMEM_VA_INVALID)
    {
        dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SET_DMTAG, _TRUE, dmaCmd);
    }

    // Perform DMA for DMEM
    {
        NvU32 memOff = 0;

        RmPhysAddr srcPhysAddr = memdescGetPhysAddr(pUcode->pUcodeMemDesc, AT_GPU, 0);
        srcPhysAddr += pUcode->dataOffset;
        if (pUcode->dmemVa != FLCN_DMEM_VA_INVALID)
        {
            srcPhysAddr -= pUcode->dmemVa;
            memOff = pUcode->dmemVa;
        }

        status = s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                                     pUcode->dmemPa,    // dest
                                     memOff,            // memOff
                                     srcPhysAddr,       // srcPhysAddr
                                     pUcode->dmemSize,  // sizeInBytes
                                     dmaCmd);
        if (status != NV_OK)
        {
            LogStr("NVX [OPENRM-HSFLCN]: DMEM dma failed status=");
            LogHex(status);
            LogStr(" srcPA=");
            LogHex(srcPhysAddr);
            LogStr(" dataOff=");
            LogHex(pUcode->dataOffset);
            LogStr(" dmemVa=");
            LogHex(pUcode->dmemVa);
            LogStr(" dmemSize=");
            LogHex(pUcode->dmemSize);
            LogStr("\n");
            return status;
        }
    }

    // Program BROM registers for PKC signature validation.
    _kgspSetupPkcParams(pGpu, pKernelFlcn, pUcode->hsSigDmemAddr, pUcode->engineIdMask, pUcode->ucodeId);

    // Set BOOTVEC to start of secure code.
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_BOOTVEC, pUcode->imemVa);

    // Write mailboxes if requested.
    if (pMailbox0 != NULL)
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0, *pMailbox0);
    if (pMailbox1 != NULL)
        kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1, *pMailbox1);

    // Start CPU now.
    kflcnStartCpu_HAL(pGpu, pKernelFlcn);

    // Wait for completion.
    {
        NvU64 nvxWaitStartNs = 0, nvxWaitEndNs = 0, nvxFreq = 0;
        NvU32 nvxFallback = 0;
        (void)osGetCurrentTick(&nvxWaitStartNs);
        status = kflcnWaitForHalt_HAL(pGpu, pKernelFlcn, GPU_TIMEOUT_DEFAULT, 0);
        if (status != NV_OK)
        {
            (void)osGetCurrentTick(&nvxWaitEndNs);
            nvx_openrm_get_time_diag(&nvxFreq, &nvxFallback);
            LogStr("NVX [OPENRM-HSFLCN]: WaitForHalt status=");
            LogHex(status);
            LogStr(" elapsedNs=");
            LogHex(nvxWaitEndNs >= nvxWaitStartNs ? nvxWaitEndNs - nvxWaitStartNs : 0);
            LogStr(" qpcFreq=");
            LogHex(nvxFreq);
            LogStr(" qpcFb=");
            LogHex(nvxFallback);
            LogStr(" cpuctl=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_CPUCTL));
            LogStr(" mb0=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0));
            LogStr(" mb1=");
            LogHex(kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1));
            LogStr("\n");
        }
    }

    // Read mailboxes if requested.
    if (pMailbox0 != NULL)
        *pMailbox0 = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0);
    if (pMailbox1 != NULL)
        *pMailbox1 = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX1);

    return status;
}

/*!
 * Load and Execute an HS Binary on request from GSP
 *
 * @param[in]      pGpu             GPU object pointer
 * @param[in]      pKernelGsp       KernelGsp object pointer
 * @param[in]      pParams          Parameters for loading and executing an HS binary
 *
 * @return NV_OK if the HS binary has been loaded and executed successfully
 */
NV_STATUS
kgspLoadAndExecuteHsBinary_GA102
(
    OBJGPU    *pGpu,
    KernelGsp *pKernelGsp,
    GspLoadExecHsBinaryParams *pParams
)
{
    NvU32               dmaCmd = 0;
    NvU32               memOff = 0;
    NvU32               data = 0;
    NV_STATUS           status;
    KernelFalcon        *pKernelFlcn = staticCast(pKernelGsp, KernelFalcon);

    // Wait for the GSP processor suspend to complete.
    status = kgspWaitForProcessorSuspend_HAL(pGpu, pKernelGsp, NV_FALSE);
    if (status != NV_OK)
    {
        NvU32 mailbox0 = kflcnRegRead_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0);
        NV_PRINTF(LEVEL_ERROR, "Timeout waiting for falcon to suspend. mailbox0: 0x%x\n", mailbox0);
        return status;
    }

    // Perform core reset.
    NV_ASSERT_OK_OR_RETURN(kflcnReset_HAL(pGpu, pKernelFlcn));

    kflcnDisableCtxReq_HAL(pGpu, pKernelFlcn);

    // Program Transcfg to fetch the DMA data
    data = GPU_REG_RD32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */));
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _TARGET, _LOCAL_FB, data);
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _MEM_TYPE, _PHYSICAL, data);
    data = FLD_SET_DRF(_PFALCON, _FBIF_TRANSCFG, _ENGINE_ID_FLAG, _BAR2_FN0, data);
    GPU_REG_WR32(pGpu, pKernelFlcn->fbifBase + NV_PFALCON_FBIF_TRANSCFG(0 /* ctxDma */), data);

    // Prepare DMA command
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _WRITE, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SIZE, _256B, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _CTXDMA, 0, dmaCmd);

    // Prepare DMA command for IMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _TRUE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x1, dmaCmd);

    // Perform DMA for IMEM
    NV_ASSERT_OK_OR_RETURN(
        s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                            pParams->ucodeImemPA,    // dest
                            pParams->ucodeImemVA,    // memOff
                            pParams->imemPhysAddr,   // srcPhysAddr
                            pParams->ucodeImemSize,  // sizeInBytes
                            dmaCmd));

    // Prepare DMA command for DMEM
    dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _IMEM, _FALSE, dmaCmd);
    dmaCmd = FLD_SET_DRF_NUM(_PFALCON, _FALCON_DMATRFCMD, _SEC, 0x0, dmaCmd);

    if (pParams->ucodeDmemVA != FLCN_DMEM_VA_INVALID)
    {
        dmaCmd = FLD_SET_DRF(_PFALCON, _FALCON_DMATRFCMD, _SET_DMTAG, _TRUE, dmaCmd);
        memOff = pParams->ucodeDmemVA;
    }

    NV_ASSERT_OK_OR_RETURN(
        s_dmaTransfer_GA102(pGpu, pKernelFlcn,
                            pParams->ucodeDmemPA,    // dest
                            memOff,                  // memOff
                            pParams->dmemPhysAddr,   // srcPhysAddr
                            pParams->ucodeDmemSize,  // sizeInBytes
                            dmaCmd));

    // Program BootRom registers for PKC signature validation.
    _kgspSetupPkcParams(pGpu, pKernelFlcn, pParams->hsSigDmemAddr,
                        pParams->engineIdMask, pParams->ucodeId);

    //
    // Write FLCN_ERR_BINARY_NOT_STARTED in falcon mailbox register
    // For binaries like ACR, which reads MAILBOX0 register to propagate error code, 0 is considered as success
    // If binary fails to start, ACR thinks it has succeeded even it is not. Writing NOT_STARTED help to identify
    // such cases.
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_MAILBOX0, FLCN_ERR_BINARY_NOT_STARTED);

    // Set BOOTVEC to start of secure code.
    kflcnRegWrite_HAL(pGpu, pKernelFlcn, NV_PFALCON_FALCON_BOOTVEC, pParams->ucodeImemVA);

    // Start CPU now
    kflcnStartCpu_HAL(pGpu, pKernelFlcn);

    NV_ASSERT_OK_OR_RETURN(kflcnWaitForHalt_HAL(pGpu, pKernelFlcn, GPU_TIMEOUT_DEFAULT, 0));

    // Resume RISC-V
    return kgspExecuteCoreResume_HAL(pGpu, pKernelGsp);
}
