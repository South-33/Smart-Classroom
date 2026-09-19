function Get-PilotAgentNextStep {
    param([AllowNull()]$WorkItem)
    if ($null -eq $WorkItem) { return $null }
    if ([string]$WorkItem.work_type -eq "operator_positive_confirmation_ready") {
        return [pscustomobject]@{
            kind = "human_confirmation"
            owner = "human_operator"
            work_type = [string]$WorkItem.work_type
            session_id = [string]$WorkItem.session_id
            command_after_confirmation = [string]$WorkItem.confirmation_command
            instruction = [string]$WorkItem.instruction
        }
    }
    if ([string]$WorkItem.review_sheet_path) {
        return [pscustomobject]@{
            kind = "inspect_hash_bound_image"
            owner = "active_coding_agent"
            work_type = [string]$WorkItem.work_type
            session_id = [string]$WorkItem.session_id
            item_id = [string]$WorkItem.item_id
            path = [string]$WorkItem.review_sheet_path
            sha256 = [string]$WorkItem.review_sheet_sha256
            zoom_command_if_ambiguous = [string]$WorkItem.agent_zoom_command
            command_after_visual_confirmation = [string]$WorkItem.confirmation_command
            instruction = [string]$WorkItem.instruction
        }
    }
    if ([string]$WorkItem.agent_zoom_command) {
        return [pscustomobject]@{
            kind = "run_then_inspect"
            owner = "active_coding_agent"
            work_type = [string]$WorkItem.work_type
            session_id = [string]$WorkItem.session_id
            item_id = [string]$WorkItem.item_id
            command = [string]$WorkItem.agent_zoom_command
            command_after_visual_confirmation = [string]$WorkItem.confirmation_command
            instruction = [string]$WorkItem.instruction
        }
    }
    if ([string]$WorkItem.command) {
        return [pscustomobject]@{
            kind = "run_command"
            owner = "active_coding_agent"
            work_type = [string]$WorkItem.work_type
            session_id = [string]$WorkItem.session_id
            item_id = [string]$WorkItem.item_id
            command = [string]$WorkItem.command
            instruction = [string]$WorkItem.instruction
        }
    }
    return [pscustomobject]@{
        kind = "read_instruction"
        owner = "active_coding_agent"
        work_type = [string]$WorkItem.work_type
        session_id = [string]$WorkItem.session_id
        item_id = [string]$WorkItem.item_id
        instruction = [string]$WorkItem.instruction
    }
}

function Get-PilotAuditResumeStep {
    param([AllowNull()]$ScheduleProjection)
    if ($null -eq $ScheduleProjection -or -not [string]$ScheduleProjection.projected_end_local) {
        return $null
    }
    $resumeAfterLocal = [DateTimeOffset]::Parse([string]$ScheduleProjection.projected_end_local).ToString("yyyy-MM-ddTHH:mm:sszzz")
    return [pscustomobject]@{
        kind = "wait_until_audit_closes"
        owner = "active_coding_agent"
        resume_after_local = $resumeAfterLocal
        command = ".\dev.ps1 validate pilot-passage cycle -Compact"
        instruction = "Leave the scheduled validation audit undisturbed. After resume_after_local, run command to preserve and scout the newly closed candidate-blind evidence."
    }
}
